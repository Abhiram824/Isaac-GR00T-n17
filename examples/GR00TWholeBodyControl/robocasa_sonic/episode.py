"""Run one SONIC latent VLA episode in RoboCasa over the live DDS bridge.

This script owns the RoboCasa MuJoCo clock, like collect_sonic_demos.py, but it
does not own stack lifecycle or retries. Use run_vla_eval.py for normal evals.
"""

import argparse
import json
import os
import shutil
import subprocess
import time

import cv2
from examples.GR00TWholeBodyControl.robocasa_sonic.protocol import (
    BridgeStep,
    ProtocolConfig,
    ProtocolError,
    SonicVLAProtocol,
    valid_body_targets,
)
import mujoco
import numpy as np
from robocasa.scripts.collect_sonic_demos import (
    SONIC_MUJOCO_SOLVER,
    _controller,
    _print_instruction,
    _valid_sonic_gains,
    reset_with_retry,
)
from robocasa.utils.sonic_vla_streaming import (
    RoboCasaVLACameraPublisher,
    VLACameraConfig,
    VLAExporterKeyboardPublisher,
    _prepare_image,
)
from robocasa.wrappers.enclosing_wall_render_wrapper import EnclosingWallRenderWrapper
import robosuite
from robosuite.controllers import load_composite_controller_config
import robosuite.macros as macros
from robosuite.scripts.collect_sonic_g1_demos import SONIC_CFG
from robosuite.utils.sonic.action_sources import DDSActionSource as UpstreamDDSActionSource
from robosuite.utils.sonic.sources import DDSCommandSource


class PolledDDSCommandSource(DDSCommandSource):
    """Read DDS commands in the sim thread so callbacks cannot starve MuJoCo."""

    def __init__(self, config, hand_poll_interval=4):
        super().__init__(config)
        self._hand_poll_interval = max(1, int(hand_poll_interval))
        self._poll_step = 0
        for subscriber in (
            self.bridge.low_cmd_suber,
            self.bridge.left_hand_cmd_suber,
            self.bridge.right_hand_cmd_suber,
        ):
            subscriber.Close()
            subscriber.Init()

    def _poll_latest_commands(self):
        bridge = self.bridge
        commands = [(bridge.low_cmd_suber, bridge.LowCmdHandler)]
        if self._poll_step % self._hand_poll_interval == 0:
            commands.extend(
                (
                    (bridge.left_hand_cmd_suber, bridge.LeftHandCmdHandler),
                    (bridge.right_hand_cmd_suber, bridge.RightHandCmdHandler),
                )
            )
        self._poll_step += 1
        for subscriber, handler in commands:
            message = subscriber.Read()
            if message is not None:
                handler(message)

    def read(self):
        self._poll_latest_commands()
        return super().read()


class PolledDDSActionSource(UpstreamDDSActionSource):
    def __init__(self, config, hand_poll_interval=4):
        self._cfg = config
        self._src = PolledDDSCommandSource(config, hand_poll_interval)
        self._engine = None
        self.gains = None


class EvalCameraPublisher(RoboCasaVLACameraPublisher):
    """Publish at the evaluator's sim-clock cadence and retain the exact VLA frame."""

    def __init__(self, config):
        super().__init__(config)
        self.last_image = None

    def publish(self, env):
        self._raise_sender_error()
        renderer, scene_option = self._get_live_renderer(env)
        timestamp = time.time()
        timestamps = {}
        images = {}
        for camera_name, output_key in zip(self._camera_names, self._output_keys):
            renderer.update_scene(
                env.sim.data._data,
                camera=camera_name,
                scene_option=scene_option,
            )
            images[output_key] = _prepare_image(renderer.render(), self.config.flip_vertical)
            timestamps[output_key] = timestamp
        self.last_image = images[self._output_keys[0]]
        self._enqueue_images(timestamps, images)
        return True


def _success(base) -> bool:
    try:
        return bool(base._check_success())
    except Exception:
        return bool(base.reward())


def _release_band(base):
    ctrl = _controller(base)
    if getattr(ctrl, "band_enabled", False):
        ctrl.release_band()
        print("[sonic-eval] released startup elastic band", flush=True)


def _reset_dds_command_latch(source):
    bridge = getattr(getattr(source, "_src", None), "bridge", None)
    if bridge is not None and hasattr(bridge, "reset"):
        bridge.reset()


def _consume_new_lowcmd(source) -> bool:
    bridge = getattr(getattr(source, "_src", None), "bridge", None)
    if bridge is None:
        return False
    lock = getattr(bridge, "low_cmd_lock", None)
    if lock is None:
        return bool(getattr(bridge, "new_low_cmd", False))
    with lock:
        is_new = bool(getattr(bridge, "new_low_cmd", False))
        bridge.new_low_cmd = False
    return is_new


def _body_z(base, body_id: int) -> float:
    return float(base.sim.data.body_xpos[body_id, 2])


def _body_upright(base, body_id: int) -> float:
    return float(base.sim.data.body_xmat[body_id].reshape(3, 3)[2, 2])


def make_eval_env(args, cfg):
    return robosuite.make(
        args.environment,
        robots=[args.robot],
        controller_configs=cfg,
        initialization_noise=None,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        ignore_done=True,
        layout_ids=args.layout,
        style_ids=args.style,
        control_freq=args.control_freq,
        mujoco_solver=args.mujoco_solver,
    )


def _runtime_summary(args, base):
    post_action_freq = max(1, round(args.control_freq / args.post_action_hz))
    render_freq = max(1, round(args.control_freq / args.render_hz))
    n_substeps = int(round(base.control_timestep / base.model_timestep))
    solver = mujoco.mjtSolver(int(base.sim.model._model.opt.solver)).name.removeprefix("mjSOL_")
    return {
        "sim_dt": float(args.sim_dt),
        "model_timestep": float(base.model_timestep),
        "control_freq": int(args.control_freq),
        "control_timestep": float(base.control_timestep),
        "n_substeps": int(n_substeps),
        "mujoco_solver": solver,
        "post_action_hz": float(args.post_action_hz),
        "post_action_freq": int(post_action_freq),
        "render_hz": float(args.render_hz),
        "render_freq": int(render_freq),
        "floor_friction": float(args.floor_friction),
        "floor_torsion": float(args.floor_torsion),
    }


def _assert_collection_runtime(args, base, log=True):
    runtime = _runtime_summary(args, base)
    problems = []
    if not np.isclose(runtime["model_timestep"], runtime["sim_dt"]):
        problems.append(f"model_timestep={runtime['model_timestep']} != sim_dt={runtime['sim_dt']}")
    if not np.isclose(runtime["control_timestep"], 1.0 / runtime["control_freq"]):
        problems.append(
            f"control_timestep={runtime['control_timestep']} != 1/control_freq={1.0 / runtime['control_freq']}"
        )
    if runtime["n_substeps"] != 1:
        problems.append(f"n_substeps={runtime['n_substeps']} != 1")
    if runtime["mujoco_solver"] != args.mujoco_solver:
        problems.append(f"mujoco_solver={runtime['mujoco_solver']} != {args.mujoco_solver}")
    if (
        int(getattr(base, "post_action_freq", runtime["post_action_freq"]))
        != runtime["post_action_freq"]
    ):
        problems.append(
            f"post_action_freq={getattr(base, 'post_action_freq', None)} != {runtime['post_action_freq']}"
        )
    if int(getattr(base, "render_freq", runtime["render_freq"])) != runtime["render_freq"]:
        problems.append(
            f"render_freq={getattr(base, 'render_freq', None)} != {runtime['render_freq']}"
        )
    if problems:
        raise RuntimeError(
            "Eval runtime does not match SONIC collection settings: " + "; ".join(problems)
        )
    if log:
        print(f"[sonic-eval] runtime: {runtime}", flush=True)
    return runtime


class EpisodeVideoWriter:
    def __init__(self, video_file: str | None, fps: float):
        self.video_file = video_file
        self.fps = fps
        self._path = None
        self._frames = 0
        self._images = []
        self._ffmpeg = shutil.which("ffmpeg")
        if self._ffmpeg is None:
            try:
                import imageio_ffmpeg

                self._ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                self._ffmpeg = None

    @property
    def path(self):
        return self._path

    @property
    def frames(self):
        return self._frames

    def begin(self):
        self.close()
        if not self.video_file:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.video_file)), exist_ok=True)
        self._path = self.video_file
        self._frames = 0
        self._images = []

    def write(self, image):
        if self._path and image is not None:
            self._images.append(np.ascontiguousarray(image, dtype=np.uint8).copy())
            self._frames += 1

    def close(self):
        if not self._images:
            return

        images, self._images = self._images, []
        height, width = images[0].shape[:2]
        if self._ffmpeg:
            cmd = [
                self._ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(self.fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                self._path,
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=4 * width * height * 3,
            )
            for image in images:
                proc.stdin.write(image.tobytes())
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace")
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed writing {self._path}: {stderr.strip()}")
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(self._path, fourcc, self.fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open eval video writer: {self._path}")
            for image in images:
                writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            writer.release()


def _bridge_step(base, wall, source, publish_image, hold):
    action = source.act(base)
    gains = source.gains if action is not None and _valid_sonic_gains(source.gains) else None
    if gains is not None:
        _controller(base).set_command_gains(gains)
    fresh_body_command = _consume_new_lowcmd(source)
    wall.step(action if action is not None else hold)
    publish_image()
    return BridgeStep(action, gains, fresh_body_command)


def _failed_episode(error, wall_time_sec=0.0, protocol=None):
    result = {
        "episode": 0,
        "success": False,
        "engaged": False,
        "steps": 0,
        "wall_time_sec": wall_time_sec,
        "sim_time_sec": 0.0,
        "rtf": 0.0,
        "has_gains": False,
        "error": error,
    }
    if protocol is not None:
        result["protocol"] = protocol
    return result


def run_episode(args, base, wall, source):
    base_body_name = base.robots[0].robot_model.root_body
    base_body_id = base.sim.model.body_name2id(base_body_name)
    image_pub = EvalCameraPublisher(
        VLACameraConfig(
            camera_name=args.vla_camera_name,
            output_key=args.vla_camera_key,
            width=args.vla_camera_width,
            height=args.vla_camera_height,
            hz=args.vla_camera_hz,
            port=args.vla_camera_port,
            flip_vertical=args.vla_camera_flip,
        )
    )
    keyboard_pub = VLAExporterKeyboardPublisher(args.keyboard_port) if args.auto_keyboard else None
    image_pub.start(base)

    camera_phase = args.control_freq

    def publish_image():
        nonlocal camera_phase
        camera_phase += args.vla_camera_hz
        if camera_phase < args.control_freq:
            return False
        camera_phase -= args.control_freq
        return image_pub.publish(base)

    hold = np.zeros(base.action_dim)
    horizon_steps = int(round(args.episode_horizon_sec * args.control_freq))
    check_every = max(1, int(round(args.control_freq / args.success_check_hz)))
    video = EpisodeVideoWriter(args.video_file, args.vla_camera_hz)
    video.begin()
    protocol_metrics = {}
    base_z_at_release = float("nan")
    base_upright_at_release = float("nan")

    def release_band():
        nonlocal base_z_at_release, base_upright_at_release
        base_z_at_release = _body_z(base, base_body_id)
        base_upright_at_release = _body_upright(base, base_body_id)
        _release_band(base)

    try:
        if keyboard_pub is None:
            return _failed_episode("automatic_sonic_protocol_disabled")

        protocol = SonicVLAProtocol(
            ProtocolConfig(
                control_timestep=base.control_timestep,
                timeout_sec=args.protocol_timeout_sec,
                init_ramp_sec=args.init_ramp_sec,
                initial_pose_hold_sec=args.initial_pose_hold_sec,
                state_host=args.state_zmq_host,
                state_port=args.state_zmq_port,
                state_topic=args.state_zmq_topic,
            ),
            keyboard=keyboard_pub,
            step=lambda: _bridge_step(base, wall, source, publish_image, hold),
            reset_body_command=lambda: _reset_dds_command_latch(source),
            release_band=release_band,
        )
        try:
            engagement = protocol.engage()
            protocol_metrics = engagement.metrics
        except ProtocolError as error:
            protocol_metrics = error.metrics
            return _failed_episode(error.reason, protocol=protocol_metrics)
        finally:
            protocol.close()

        min_base_z = base_z_at_release
        min_base_upright = base_upright_at_release
        fall_error = None
        engaged = True
        gains = engagement.gains
        success = False
        steps = 0
        sim_error = None
        release_action = np.asarray(engagement.action, dtype=np.float32)
        max_body_command_delta = 0.0
        fresh_lowcmd_count = 0
        last_fresh_lowcmd = time.perf_counter()
        trace_actions = []
        trace_qpos = []
        trace_base_z = []
        trace_base_upright = []
        source_sec = step_sec = camera_sec = video_sec = success_sec = 0.0
        start_wall = time.perf_counter()
        next_t = start_wall
        last_rtf_log = start_wall
        print("[sonic-eval] episode start", flush=True)

        while steps < horizon_steps:
            started = time.perf_counter()
            action = source.act(base)
            fresh_lowcmd = _consume_new_lowcmd(source)
            source_sec += time.perf_counter() - started
            fresh_lowcmd_count += int(fresh_lowcmd)
            if fresh_lowcmd:
                last_fresh_lowcmd = time.perf_counter()
            if action is not None and source.gains:
                _controller(base).set_command_gains(source.gains)
                if _valid_sonic_gains(source.gains):
                    gains = source.gains
                engaged = True

            applied_action = np.asarray(action if action is not None else hold)
            if not valid_body_targets(action):
                fall_error = "command_stream:invalid_body_targets"
                print(f"[sonic-eval] {fall_error}", flush=True)
                break
            if time.perf_counter() - last_fresh_lowcmd > 0.25:
                fall_error = "command_stream:lowcmd_timeout"
                print(f"[sonic-eval] {fall_error}", flush=True)
                break
            if action is not None:
                max_body_command_delta = max(
                    max_body_command_delta,
                    float(np.max(np.abs(applied_action[:29] - release_action[:29]))),
                )

            try:
                started = time.perf_counter()
                wall.step(action if action is not None else hold)
                step_sec += time.perf_counter() - started
                started = time.perf_counter()
                published = publish_image()
                camera_sec += time.perf_counter() - started
                if published:
                    started = time.perf_counter()
                    video.write(image_pub.last_image)
                    video_sec += time.perf_counter() - started
            except mujoco.FatalError as err:
                print(f"[sonic-eval] simulator step error: {err}", flush=True)
                sim_error = f"simulator_step:{err}"
                break

            base_z = _body_z(base, base_body_id)
            base_upright = _body_upright(base, base_body_id)
            trace_actions.append(applied_action.copy())
            trace_qpos.append(base.sim.data.qpos.copy())
            trace_base_z.append(base_z)
            trace_base_upright.append(base_upright)
            if np.isfinite(base_z):
                min_base_z = min(min_base_z, base_z)
                if base_z < args.fall_height_threshold:
                    fall_error = f"robot_fell_below_{args.fall_height_threshold:.2f}m"
                    print(
                        f"[sonic-eval] {fall_error}: base_z={base_z:.3f}, steps={steps}", flush=True
                    )
                    break
            if np.isfinite(base_upright):
                min_base_upright = min(min_base_upright, base_upright)
                if base_upright < args.fall_upright_threshold:
                    fall_error = "robot_not_upright"
                    print(
                        f"[sonic-eval] {fall_error}: upright={base_upright:.3f}, steps={steps}",
                        flush=True,
                    )
                    break

            if engaged:
                steps += 1
                if steps % check_every == 0:
                    started = time.perf_counter()
                    success = _success(base)
                    success_sec += time.perf_counter() - started
                    if success:
                        break

            now = time.perf_counter()
            if args.rtf_log and now - last_rtf_log >= 2.0:
                sim_time = steps * base.control_timestep
                wall_time = max(1e-9, now - start_wall)
                print(
                    f"[sonic-eval] steps={steps} rtf={sim_time / wall_time:.3f} "
                    f"base_z={_body_z(base, base_body_id):.3f} "
                    f"upright={_body_upright(base, base_body_id):.3f} "
                    f"camera_pub={image_pub.publish_count} "
                    f"drop={image_pub.drop_count}",
                    flush=True,
                )
                last_rtf_log = now

            next_t += base.control_timestep
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

        wall_elapsed = time.perf_counter() - start_wall
        video.close()
        if args.trace_file:
            np.savez_compressed(
                args.trace_file,
                action=np.asarray(trace_actions),
                qpos=np.asarray(trace_qpos),
                base_z=np.asarray(trace_base_z),
                base_upright=np.asarray(trace_base_upright),
                release_action=release_action,
            )
        result = {
            "episode": 0,
            "success": success,
            "engaged": engaged,
            "steps": steps,
            "wall_time_sec": wall_elapsed,
            "sim_time_sec": steps * base.control_timestep,
            "rtf": (steps * base.control_timestep) / wall_elapsed if wall_elapsed > 0 else 0.0,
            "has_gains": gains is not None,
            "protocol": protocol_metrics,
            "base_z_at_release": base_z_at_release,
            "base_upright_at_release": base_upright_at_release,
            "min_base_z": min_base_z,
            "min_base_upright": min_base_upright,
            "final_base_z": _body_z(base, base_body_id),
            "final_base_upright": _body_upright(base, base_body_id),
            "fresh_lowcmd_count": fresh_lowcmd_count,
            "max_body_command_delta_from_release": max_body_command_delta,
            "timing_ms_per_step": {
                "source": 1000.0 * source_sec / max(1, steps),
                "sim_step": 1000.0 * step_sec / max(1, steps),
                "camera": 1000.0 * camera_sec / max(1, steps),
                "video_copy": 1000.0 * video_sec / max(1, steps),
                "success_check": 1000.0 * success_sec / max(1, steps),
            },
            "trace_path": args.trace_file,
            "video_path": video.path,
            "video_frames": video.frames,
        }
        if fall_error is not None:
            result["error"] = fall_error
        elif sim_error is not None:
            result["error"] = sim_error
        return result
    finally:
        if keyboard_pub is not None:
            keyboard_pub.close()
        video.close()
        image_pub.close()


def get_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--environment", default="CloseStandMixerHead")
    ap.add_argument("--layout", type=int, default=1)
    ap.add_argument("--style", type=int, default=1)
    ap.add_argument("--robot", default="SonicG1")
    ap.add_argument(
        "--mujoco-solver",
        choices=(SONIC_MUJOCO_SOLVER,),
        default=SONIC_MUJOCO_SOLVER,
        help="SONIC evaluation is pinned to the PR #212 PGS collection runtime.",
    )
    ap.add_argument("--result-file", required=True)
    ap.add_argument("--video-file", default=None)
    ap.add_argument("--trace-file", default=None)
    ap.add_argument("--instruction-file")
    ap.add_argument("--deploy-ready-file")
    ap.add_argument("--deploy-ready-timeout-sec", type=float, default=150.0)
    ap.add_argument("--episode-horizon-sec", type=float, default=40.0)
    ap.add_argument("--sim-dt", type=float, default=0.005)
    ap.add_argument("--control-freq", type=int, default=200)
    ap.add_argument("--post-action-hz", type=float, default=20.0)
    ap.add_argument("--render-hz", type=float, default=20.0)
    ap.add_argument("--floor-friction", type=float, default=1.0)
    ap.add_argument("--floor-torsion", type=float, default=0.005)
    ap.add_argument("--wall-alpha", type=float, default=0.0)
    ap.add_argument("--rtf-log", action="store_true")
    ap.add_argument("--success-check-hz", type=float, default=10.0)
    ap.add_argument("--auto-keyboard", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keyboard-port", type=int, default=5580)
    ap.add_argument("--protocol-timeout-sec", type=float, default=30.0)
    ap.add_argument("--init-ramp-sec", type=float, default=3.5)
    ap.add_argument("--initial-pose-hold-sec", type=float, default=1.0)
    ap.add_argument("--state-zmq-host", default="localhost")
    ap.add_argument("--state-zmq-port", type=int, default=5557)
    ap.add_argument("--state-zmq-topic", default="g1_debug")
    ap.add_argument("--dds-domain-id", type=int, default=0)
    ap.add_argument("--fall-height-threshold", type=float, default=0.45)
    ap.add_argument("--fall-upright-threshold", type=float, default=0.65)
    ap.add_argument("--vla-camera-port", type=int, default=5555)
    ap.add_argument("--vla-camera-name", default="robot0_head_camera")
    ap.add_argument("--vla-camera-key", default="ego_view")
    ap.add_argument("--vla-camera-width", type=int, default=640)
    ap.add_argument("--vla-camera-height", type=int, default=480)
    ap.add_argument("--vla-camera-hz", type=float, default=30.0)
    ap.add_argument("--vla-camera-flip", action="store_true", default=False)
    ap.add_argument("--os-exit-after-eval", action="store_true")
    return ap.parse_args()


def _write_result(path, result):
    summary = {
        "successes": int(result["success"]),
        "episodes": 1,
        "success_rate": float(result["success"]),
        "results": [result],
    }
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as file:
        json.dump(summary, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp_path, path)
    print(f"[sonic-eval] result: {result}", flush=True)
    print(f"[sonic-eval] wrote {path}", flush=True)


def _write_instruction(
    path,
    environment,
    instruction,
    runtime,
    episode_metadata,
):
    if not path:
        return
    payload = {
        "environment": environment,
        "instruction": instruction,
        "mujoco_solver": runtime["mujoco_solver"],
        "runtime": runtime,
        "episode_metadata": episode_metadata,
    }
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp_path, path)


def _wait_for_deploy_ready(path, timeout):
    if not path:
        return
    deadline = time.monotonic() + timeout
    while not os.path.exists(path):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"deploy readiness timed out after {timeout:.1f}s")
        time.sleep(0.05)
    os.unlink(path)
    print("[sonic-eval] deploy ready; starting DDS exchange", flush=True)


def main():
    args = get_args()
    macros.SIMULATION_TIMESTEP = args.sim_dt
    cfg = load_composite_controller_config(controller=SONIC_CFG)
    base = make_eval_env(args, cfg)
    wall = EnclosingWallRenderWrapper(base, alpha=args.wall_alpha, enabled=True)
    reset_with_retry(wall, base, args)
    runtime = _assert_collection_runtime(args, base)
    _print_instruction(base)
    episode_metadata = base.get_ep_meta()
    instruction = str(episode_metadata.get("lang") or args.environment)
    _write_instruction(
        args.instruction_file,
        args.environment,
        instruction,
        runtime,
        episode_metadata,
    )
    print(f"[sonic-eval] instruction ready: {instruction}", flush=True)
    print(
        f"[sonic-eval] {1.0 / args.sim_dt:.0f} Hz physics | control_freq {args.control_freq}",
        flush=True,
    )
    controller_cfg = _controller(base)._cfg
    controller_cfg["DOMAIN_ID"] = args.dds_domain_id
    print(f"[sonic-eval] DDS domain {args.dds_domain_id}", flush=True)
    source = PolledDDSActionSource(
        controller_cfg,
        hand_poll_interval=4,
    )
    source.reset(base)
    print("[sonic-eval] DDS bridge ready", flush=True)
    _wait_for_deploy_ready(args.deploy_ready_file, args.deploy_ready_timeout_sec)
    try:
        result = run_episode(args, base, wall, source)
        result["environment"] = args.environment
        result["instruction"] = instruction
        result["runtime"] = runtime
        result["episode_metadata"] = episode_metadata
        _write_result(args.result_file, result)
        if args.os_exit_after_eval:
            os._exit(0)
    finally:
        wall.close()


if __name__ == "__main__":
    main()
