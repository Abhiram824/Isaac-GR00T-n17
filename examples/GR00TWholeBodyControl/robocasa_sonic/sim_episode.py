"""One RoboCasa-G1 benchmark episode, simulator side, driven live by SONIC.

run_eval.py starts this process first, then the SONIC C++ deploy and run_vla_inference.py, all in
one network namespace. This process builds the seeded kitchen as the RoboCasa-G1 benchmark
protocol specifies, writes the episode instruction to INSTRUCTION_FILE (run_eval.py passes it to
run_vla_inference.py as the prompt), waits for DEPLOY_READY_FILE, then runs MuJoCo in real time at
200 Hz:

- Startup, while the elastic band holds the pelvis: C++'s default stand for 3.5 s, then 'k',
  then 'i' repeated until C++ reports the initial standing token, a 1 s hold, then 'p', and at
  the first policy token the band is released. This is SONIC's documented k -> i -> p sequence;
  each key is acknowledged through C++'s g1_debug state before the next.
- The episode: SONIC's joint targets drive the robot while run_vla_inference.py queries the
  policy asynchronously, as on the real robot. It ends at the first positive reward (success),
  after `horizon_steps` simulation steps (timeout), or when the pelvis drops below
  FALL_PELVIS_HEIGHT (fall).

The real-time factor (simulated time / wall time) is asserted. An asynchronous policy that is
evaluated slower than real time gets inference time it would not get on the robot, so an episode
whose RTF drops below MIN_WINDOW_RTF in any 1 s window, or below MIN_EPISODE_RTF over the whole
episode, raises RtfViolation and gets no score.
"""

import argparse
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import imageio
import mujoco
import numpy as np
import robosuite
import robosuite.macros as macros
from robosuite.controllers import load_composite_controller_config
from robosuite.scripts.collect_sonic_g1_demos import SONIC_CFG, match_base_sim_physics
from robosuite.utils.sonic.bridge import SonicRobosuiteBridge

import robocasa  # noqa: F401  registers the kitchen environments
from robocasa.utils.sonic_vla_streaming import (
    RoboCasaVLACameraPublisher,
    VLACameraConfig,
    VLAExporterKeyboardPublisher,
)
from robocasa.wrappers.enclosing_wall_render_wrapper import EnclosingWallRenderWrapper

from gear_sonic.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber
from gear_sonic.utils.inference.initial_poses import LATENT_INITIAL_MOTION_TOKEN

CONTROL_HZ = 200  # one physics step per control step, as in collection
BASE_SEED = 20261020
MIN_WINDOW_RTF = 0.90
MIN_EPISODE_RTF = 0.97
MAX_LAG_S = 0.1  # the loop catches up on at most this much lost wall time
FALL_PELVIS_HEIGHT = 0.3  # m; the standing pelvis is at about 0.79 m
STARTUP_TIMEOUT_STEPS = 60 * CONTROL_HZ
STAND_STEPS = int(3.5 * CONTROL_HZ)
I_REPEAT_STEPS = int(0.5 * CONTROL_HZ)
INITIAL_HOLD_STEPS = 1 * CONTROL_HZ
VIDEO_HZ = 10

# Ports of SONIC's defaults (run_vla_inference.py, the C++ deploy, run_data_exporter.py).
CAMERA_PORT = 5555
STATE_PORT = 5557
KEYBOARD_PORT = 5580


class RtfViolation(RuntimeError):
    pass


class StartupTimeout(RuntimeError):
    pass


def episode_seed(task, episode, base_seed=BASE_SEED):
    digest = hashlib.sha256(f"{base_seed}:{task}:{episode}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def make_env(task, seed):
    """Build and reset the episode's kitchen as the benchmark protocol specifies."""
    macros.SIMULATION_TIMESTEP = 1.0 / CONTROL_HZ
    np.random.seed(seed % 2**32)
    random.seed(seed)
    env = robosuite.make(
        task, robots=["SonicG1"],
        controller_configs=load_composite_controller_config(controller=SONIC_CFG),
        control_freq=CONTROL_HZ, mujoco_solver="PGS", seed=seed, initialization_noise=None,
        layout_ids=-1, style_ids=None, has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, use_object_obs=False, ignore_done=True, translucent_robot=False,
        randomize_cameras=False, generative_textures=None,
    )
    env.rng = np.random.default_rng(seed)
    env.unset_ep_meta()
    EnclosingWallRenderWrapper(env, alpha=0.0, enabled=True).reset()
    model = env.sim.model._model
    match_base_sim_physics(model, floor_friction=1.0, floor_torsion=0.005)
    model.opt.solver = int(mujoco.mjtSolver.mjSOL_PGS)
    env.post_action_freq = 10  # task bookkeeping (reward, success) at 20 Hz
    if hasattr(env, "_last_post_action"):
        del env._last_post_action
    env.set_ep_meta(env.get_ep_meta())
    return env


def _same_token(token, reference):
    return token is not None and token.shape == reference.shape and np.array_equal(token, reference)


class Startup:
    """SONIC's k -> i -> p startup, each key acknowledged through C++'s g1_debug state. Advanced
    once per simulation step; `step` counts steps since the loop started."""

    def __init__(self, keyboard, state_sub):
        self.keyboard, self.state_sub = keyboard, state_sub
        self.initial_token = np.asarray(LATENT_INITIAL_MOTION_TOKEN, dtype=np.float32).reshape(-1)
        self.phase = "stand"
        self.engaged_steps = 0
        self.baseline = -1  # g1_debug index the next acknowledgement must exceed
        self.last_index = -1
        self.next_i_step = self.hold_until = 0

    def _new_state(self):
        """The latest g1_debug message newer than the baseline: (index, token) or (None, None)."""
        message = self.state_sub.get_msg()
        if not message or "index" not in message:
            return None, None
        index = int(np.asarray(message["index"]).reshape(-1)[0])
        if index <= self.baseline:
            return None, None
        token = message.get("token_state")
        token = None if token is None else np.asarray(token, dtype=np.float32).reshape(-1)
        return index, token

    def _send(self, key, index):
        self.keyboard.send(key)
        self.baseline = index

    def tick(self, step, engaged):
        """Returns True once the policy is in control."""
        index, token = self._new_state()
        if index is not None:
            self.last_index = index
        last = self.last_index
        if self.phase == "stand":  # C++ default-standing commands for STAND_STEPS
            self.engaged_steps = self.engaged_steps + 1 if engaged else 0
            if self.engaged_steps >= STAND_STEPS:
                self._send("k", last)
                self.phase = "k"
        elif self.phase == "k" and index is not None:  # C++ entered control
            self.phase, self.next_i_step = "i", step
        elif self.phase == "i":
            if step >= self.next_i_step:
                self._send("i", last)
                self.next_i_step = step + I_REPEAT_STEPS
            elif _same_token(token, self.initial_token):
                self.phase, self.hold_until = "hold", step + INITIAL_HOLD_STEPS
        elif self.phase == "hold" and step >= self.hold_until:
            self._send("p", last)
            self.phase = "p"
        elif self.phase == "p" and token is not None and not _same_token(token, self.initial_token):
            self.phase = "policy"
            return True
        return False


def run_episode(env, bridge, horizon_steps, video_file):
    """Run the startup and the episode in real time. Returns the result fields."""
    controller = env.robots[0].composite_controller
    pelvis = controller.motor_map.pelvis_body_id
    camera = RoboCasaVLACameraPublisher(VLACameraConfig(
        camera_names=["robot0_head_camera"], output_keys=["ego_view"], width=640, height=480,
        hz=30.0, port=CAMERA_PORT))
    camera.start(env)
    keyboard = VLAExporterKeyboardPublisher(KEYBOARD_PORT)
    startup = Startup(keyboard, ZMQStateSubscriber(port=STATE_PORT))
    video_renderer = mujoco.Renderer(env.sim.model._model, 480, 640) if video_file else None
    frames = []
    no_torque = np.zeros(env.action_dim)  # until SONIC commands, the band alone holds the robot

    step = 0
    episode_step = None
    outcome = None
    episode_wall_start = window_start = None
    min_window_rtf = float("inf")
    next_time = time.perf_counter()
    try:
        while outcome is None:
            action = bridge.get_sonic_action(env)
            _, reward, _, _ = env.step(no_torque if action is None else action)
            camera.maybe_publish(env)
            step += 1

            if episode_step is None:
                if startup.tick(step, engaged=action is not None):
                    controller.release_band()
                    episode_step = 0
                    episode_wall_start = window_start = time.perf_counter()
                elif step >= STARTUP_TIMEOUT_STEPS:
                    raise StartupTimeout(f"no policy control after {step / CONTROL_HZ:.0f} s "
                                         f"(stuck in phase {startup.phase!r})")
            else:
                episode_step += 1
                if reward > 0:
                    outcome = "success"
                elif env.sim.data.xpos[pelvis][2] < FALL_PELVIS_HEIGHT:
                    outcome = "fall"
                elif episode_step >= horizon_steps:
                    outcome = "timeout"
                if video_renderer is not None and episode_step % (CONTROL_HZ // VIDEO_HZ) == 0:
                    video_renderer.update_scene(env.sim.data._data, camera="robot0_head_camera")
                    frames.append(video_renderer.render())
                if episode_step % CONTROL_HZ == 0:  # one simulated second
                    now = time.perf_counter()
                    window_rtf = 1.0 / (now - window_start)
                    min_window_rtf = min(min_window_rtf, window_rtf)
                    window_start = now
                    print(f"[rtf] {episode_step // CONTROL_HZ:4d} s  {window_rtf:.3f}", flush=True)
                    if window_rtf < MIN_WINDOW_RTF:
                        raise RtfViolation(f"RTF {window_rtf:.3f} < {MIN_WINDOW_RTF} in the 1 s "
                                           f"window ending at {episode_step / CONTROL_HZ:.0f} s")

            # Keep real time: after a slow step, run the next steps without sleeping until the
            # loop is back on schedule. A backlog over MAX_LAG_S is dropped instead (the sim
            # falls behind the wall clock), and the RTF assert catches that.
            next_time += env.control_timestep
            remaining = next_time - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            elif remaining < -MAX_LAG_S:
                next_time = time.perf_counter()
        episode_wall_seconds = time.perf_counter() - episode_wall_start
    finally:
        camera.close()
        keyboard.close()

    episode_rtf = (episode_step / CONTROL_HZ) / episode_wall_seconds
    if episode_rtf < MIN_EPISODE_RTF:
        raise RtfViolation(f"episode RTF {episode_rtf:.3f} < {MIN_EPISODE_RTF}")
    if frames:
        imageio.mimwrite(video_file, frames, fps=VIDEO_HZ)
    return dict(outcome=outcome, steps=episode_step, sim_seconds=episode_step / CONTROL_HZ,
                startup_seconds=(step - episode_step) / CONTROL_HZ, rtf=round(episode_rtf, 4),
                rtf_min_window=round(min(min_window_rtf, episode_rtf), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--horizon-steps", type=int, required=True,
                        help="episode limit in 200 Hz simulation steps")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="gets instruction.txt, result.json and (with --video) episode.mp4")
    parser.add_argument("--deploy-ready-timeout", type=float, default=900.0,
                        help="seconds to wait for run_eval.py to start SONIC (first TensorRT "
                             "engine builds take minutes)")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()

    seed = episode_seed(args.task, args.episode)
    result = dict(task=args.task, episode=args.episode, seed=seed, mujoco=mujoco.__version__)
    exit_code = 0
    try:
        env = make_env(args.task, seed)
        # Create the DDS bridge before run_eval.py starts SONIC: gear_sonic's UnitreeSdk2Bridge
        # starts its command subscribers before creating their locks, so a command arriving
        # during construction kills the subscriber thread.
        bridge = SonicRobosuiteBridge(env.robots[0].composite_controller.sonic_config)
        result["instruction"] = env.get_ep_meta()["lang"]
        (args.out_dir / "instruction.txt").write_text(result["instruction"])
        ready = args.out_dir / "deploy_ready"
        deadline = time.monotonic() + args.deploy_ready_timeout
        while not ready.exists():
            if time.monotonic() > deadline:
                raise StartupTimeout("SONIC deploy did not become ready")
            time.sleep(0.1)
        video_file = args.out_dir / "episode.mp4" if args.video else None
        result.update(run_episode(env, bridge, args.horizon_steps, video_file))
    except Exception as error:  # every failure is recorded; run_eval.py decides on a retry
        result.update(outcome="rtf_violation" if isinstance(error, RtfViolation) else "error",
                      error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        exit_code = 1
    (args.out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "traceback"}), flush=True)
    os._exit(exit_code)  # do not wait on ZMQ/DDS/renderer threads


if __name__ == "__main__":
    main()
