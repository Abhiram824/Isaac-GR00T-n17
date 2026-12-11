"""Evaluate an N1.7 checkpoint on the RoboCasa-G1 benchmark synchronously: the simulator pauses
while the policy infers, as in the benchmark protocol (robocasa-g1 docs/g1/evaluation.md).

Instead of the C++ SONIC deploy (which runs on the wall clock, see run_eval.py), the SONIC token
decoder runs in Python with ONNX Runtime and is stepped with the simulation: every 50 Hz policy row
is decoded into body targets that are held for four 200 Hz physics steps, with the Dex3 hand clamp
applied at every physics step. The policy executes 20 rows of each 40-row chunk before it is
queried again. Real time does not matter, so any machine works and the MuJoCo version that
recorded the released data (3.3.1) can be used.

    python sync_eval.py run --checkpoint CKPT --out-dir OUT --gpus 0,1,2,3 --workers-per-gpu 3 \
        --decoder GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_decoder.onnx
    python run_eval.py summarize --out-dir OUT

Each worker process loads the policy on its GPU and runs its share of the 50 x 30 episodes.
Results use run_eval.py's format; episodes already in OUT/results are skipped.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

CONTROL_HZ = 50
SUBSTEPS = 4  # 200 Hz physics steps per policy row
EXECUTION_HORIZON = 20  # policy rows executed before the next query
FALL_PELVIS_HEIGHT = 0.3
MAX_TOKEN_ABS = 1.25  # run_vla_inference.py skips chunks beyond this bound

# Dataset hand state is the Dex3 motor order (thumb 0-2, middle 0-1, index 0-1) reindexed so
# the four finger joints come first. Hand actions stay in motor order.
HAND_MOTOR_TO_DATASET = [3, 4, 5, 6, 0, 1, 2]

# SONIC decoder (GR00T-WholeBodyControl gear_sonic_deploy: policy/release/
# observation_config_sonic_release.yaml, include/policy_parameters.hpp, dex3_hands.hpp).
MOTOR_TO_POLICY = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                   16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
POLICY_TO_MOTOR = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
                   11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]
DEFAULT_BODY_Q = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0,
                           0, 0, 0, 0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])
_MOTOR_TYPES = ["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020",
                "7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020",
                "7520_14", "5020", "5020",
                "5020", "5020", "5020", "5020", "5020", "4010", "4010",
                "5020", "5020", "5020", "5020", "5020", "4010", "4010"]
_ARMATURE = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
_STIFFNESS = np.array([_ARMATURE[m] * (10 * 2 * 3.1415926535) ** 2 for m in _MOTOR_TYPES])
BODY_ACTION_SCALE = 0.25 * np.array([_EFFORT[m] for m in _MOTOR_TYPES]) / _STIFFNESS
HISTORY_FRAMES = 10
HAND_MAX_DELTA_Q = 0.25
HAND_LIMITS = {  # (max, min) per joint, motor order
    True: (np.array([1.05, 1.05, 1.75, 0, 0, 0, 0]),
           np.array([-1.05, -0.724, 0, -1.57, -1.75, -1.57, -1.75])),
    False: (np.array([1.05, 0.742, 0, 1.57, 1.75, 1.57, 1.75]),
            np.array([-1.05, -1.05, -1.75, 0, 0, 0, 0])),
}


def clamp_hand_target(target, measured, is_left):
    """Dex3Hands::writeOnce: limit toward the closing direction, then to within 0.25 rad of the
    measured joint position."""
    upper, lower = HAND_LIMITS[is_left]
    desired = np.array(target, dtype=np.float64)
    closing_up, closing_down = (desired > 0) & (upper > 0), (desired < 0) & (lower < 0)
    desired[closing_up] = np.minimum(desired[closing_up], upper[closing_up])
    desired[closing_down] = np.maximum(desired[closing_down], lower[closing_down])
    return measured + np.clip(desired - measured, -HAND_MAX_DELTA_Q, HAND_MAX_DELTA_Q)


class SonicDecoder:
    """The 50 Hz SONIC decoder of g1_deploy_onnx_ref: a 64-value token plus 10-frame histories of
    base angular velocity, body joint positions (minus default) and velocities, the previous
    decoder output, and projected gravity, in IsaacLab joint order."""

    def __init__(self, model_path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        """Zeroed histories, as the C++ StateLogger pads missing frames; its zero quaternion
        rotates gravity to +Z in the padded frames."""
        self.angular = np.zeros((HISTORY_FRAMES, 3))
        self.positions = np.zeros((HISTORY_FRAMES, 29))
        self.velocities = np.zeros((HISTORY_FRAMES, 29))
        self.actions = np.zeros((HISTORY_FRAMES, 29))
        self.gravity = np.zeros((HISTORY_FRAMES, 3))
        self.gravity[:, 2] = 1.0
        self.last_action = np.zeros(29)

    def step(self, token, body_q, body_dq, angular_velocity, projected_gravity):
        """Returns the 29 body position targets in motor order."""
        def push(history, current):
            return np.concatenate([history[1:], current[None]])

        self.angular = push(self.angular, angular_velocity)
        self.positions = push(self.positions, (body_q - DEFAULT_BODY_Q)[MOTOR_TO_POLICY])
        self.velocities = push(self.velocities, body_dq[MOTOR_TO_POLICY])
        self.actions = push(self.actions, self.last_action)  # the previous output, a(t-1)
        self.gravity = push(self.gravity, projected_gravity)
        observation = np.concatenate([token] + [history.reshape(-1) for history in (
            self.angular, self.positions, self.velocities, self.actions, self.gravity)])
        action = self.session.run(["action"], {"obs_dict": observation[None].astype(np.float32)})[0][0]
        self.last_action = action.astype(np.float64)
        return DEFAULT_BODY_Q + self.last_action[POLICY_TO_MOTOR] * BODY_ACTION_SCALE


def projected_gravity_from_wxyz(quat):
    """World gravity [0, 0, -1] in the pelvis frame."""
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1])


def run_episode(policy, decoder, task, episode, horizon_steps):
    """One episode from its benchmark seed. Returns the result fields."""
    import mujoco

    from sim_episode import episode_seed, make_env

    seed = episode_seed(task, episode)
    env = make_env(task, seed)
    controller = env.robots[0].composite_controller
    controller.release_band()  # the protocol has no unscored warm-up
    motors = controller.motor_map
    data = env.sim.data._data
    body, left, right = motors.qpos_adr[:29], motors.qpos_adr[29:36], motors.qpos_adr[36:43]
    renderer = mujoco.Renderer(env.sim.model._model, 480, 640)
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[0], scene_option.geomgroup[1] = 0, 1  # visual geometry only
    instruction = env.get_ep_meta()["lang"]
    decoder.reset()
    policy.reset()

    def observe():
        quat = data.qpos[motors.base_qpos_adr + 3:motors.base_qpos_adr + 7]
        q = data.qpos[body]
        state = {"left_leg": q[0:6], "right_leg": q[6:12], "waist": q[12:15],
                 "left_arm": q[15:22], "right_arm": q[22:29],
                 "left_hand": data.qpos[left][HAND_MOTOR_TO_DATASET],
                 "right_hand": data.qpos[right][HAND_MOTOR_TO_DATASET],
                 "projected_gravity": projected_gravity_from_wxyz(quat)}
        renderer.update_scene(data, camera="robot0_head_camera", scene_option=scene_option)
        return {"video": {"ego_view": renderer.render()[None, None]},
                "state": {key: np.asarray(value, np.float32)[None, None] for key, value in state.items()},
                "language": {"annotation.human.task_description": [[instruction]]}}

    steps = 0
    chunk, row = None, 0
    outcome = None
    try:
        while outcome is None:
            action, _ = policy.get_action(observe())
            action = {key.replace("action.", ""): np.asarray(value)[0] for key, value in action.items()}
            if chunk is None or np.abs(action["motion_token"]).max() <= MAX_TOKEN_ABS:
                chunk, row = action, 0  # like run_vla_inference.py, keep the old chunk otherwise
            for _ in range(EXECUTION_HORIZON):
                body_target = decoder.step(
                    chunk["motion_token"][row], data.qpos[body], data.qvel[motors.qvel_adr[:29]],
                    data.qvel[motors.base_qvel_adr + 3:motors.base_qvel_adr + 6],
                    projected_gravity_from_wxyz(data.qpos[motors.base_qpos_adr + 3:motors.base_qpos_adr + 7]))
                for _ in range(SUBSTEPS):
                    left_target = clamp_hand_target(chunk["left_hand_joints"][row], data.qpos[left], True)
                    right_target = clamp_hand_target(chunk["right_hand_joints"][row], data.qpos[right], False)
                    _, reward, _, _ = env.step(np.concatenate([body_target, left_target, right_target]))
                    steps += 1
                    if reward > 0:
                        outcome = "success"
                    elif data.xpos[motors.pelvis_body_id][2] < FALL_PELVIS_HEIGHT:
                        outcome = "fall"
                    elif steps >= horizon_steps:
                        outcome = "timeout"
                    if outcome:
                        break
                if outcome:
                    break
                row = min(row + 1, len(chunk["motion_token"]) - 1)  # hold the last row of a chunk
    finally:
        renderer.close()
        env.close()
    return dict(seed=seed, instruction=instruction, outcome=outcome, steps=steps,
                sim_seconds=steps / (CONTROL_HZ * SUBSTEPS), mode="sync")


def run_worker(args):
    """Load the policy on this worker's GPU and run its shard of the episodes."""
    import mujoco
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    from run_eval import HORIZON_STEPS, SPLIT_OF, planned_episodes, result_path

    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.UNITREE_G1_SONIC,
                         model_path=str(args.checkpoint), device="cuda")
    decoder = SonicDecoder(args.decoder)
    for task, episode in planned_episodes(args.tasks, args.episodes)[args.shard::args.num_shards]:
        final = result_path(args.out_dir, task, episode)
        if final.exists():
            continue
        result = dict(task=task, episode=episode, mujoco=mujoco.__version__)
        started = time.time()
        try:
            result.update(run_episode(policy, decoder, task, episode, HORIZON_STEPS[SPLIT_OF[task]]))
        except Exception as error:
            result.update(outcome="error", error=f"{type(error).__name__}: {error}",
                          traceback=traceback.format_exc())
        result["wall_seconds"] = round(time.time() - started, 1)
        final.write_text(json.dumps(result, indent=2))
        print(f"[worker {args.shard}] {task} {episode}: {result['outcome']}", flush=True)


def run(args):
    from run_eval import summarize

    (args.out_dir / "results").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "logs").mkdir(exist_ok=True)
    slots = [int(gpu) for gpu in args.gpus.split(",") for _ in range(args.workers_per_gpu)]
    workers = []
    for shard, gpu in enumerate(slots):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_GL="egl",
                   MUJOCO_EGL_DEVICE_ID=str(gpu), OMP_NUM_THREADS="1")
        command = [sys.executable, str(Path(__file__).resolve()), "worker",
                   "--checkpoint", str(args.checkpoint), "--decoder", str(args.decoder),
                   "--out-dir", str(args.out_dir), "--episodes", str(args.episodes),
                   "--shard", str(shard), "--num-shards", str(len(slots)), "--tasks", *args.tasks]
        log = open(args.out_dir / "logs" / f"worker_{shard}_gpu{gpu}.log", "w")
        workers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [worker.wait() for worker in workers]
    summarize(args)
    sys.exit(max(codes))


def main():
    from run_eval import ATOMIC_SEEN, COMPOSITE_SEEN, COMPOSITE_UNSEEN

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "worker"):
        sub = commands.add_parser(name)
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--decoder", type=Path, required=True,
                         help="SONIC model_decoder.onnx (nvidia/GEAR-SONIC, see the benchmark protocol)")
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--tasks", nargs="+", default=ATOMIC_SEEN + COMPOSITE_SEEN + COMPOSITE_UNSEEN)
        sub.add_argument("--episodes", type=int, default=30, help="episodes per task")
        if name == "run":
            sub.add_argument("--gpus", required=True, help="comma-separated GPU ids")
            sub.add_argument("--workers-per-gpu", type=int, default=1)
        else:
            sub.add_argument("--shard", type=int, required=True)
            sub.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
