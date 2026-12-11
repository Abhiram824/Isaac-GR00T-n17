"""Evaluate an N1.7 checkpoint on the RoboCasa-G1 benchmark (50 tasks x 30 episodes) with SONIC.

Each GPU runs one stack inside its own network namespace (`unshare -rn`), because the SONIC C++
deploy always uses DDS domain 0 and fixed ZMQ ports. A stack keeps one PolicyServer warm and, for
every episode, starts a fresh simulator (sim_episode.py), C++ deploy and run_vla_inference.py,
then stops the deploy and inference process groups. Inference is asynchronous and the simulator
runs in real time; sim_episode.py asserts the real-time factor.

    python run_eval.py run --checkpoint CKPT --out-dir OUT --gpus 0,1,2,3 \
        --gear-repo GR00T-WholeBodyControl --sim-python SIM_PY --groot-python GROOT_PY
    python run_eval.py summarize --out-dir OUT

Episodes already in OUT/results are skipped, so `run` resumes. A failed episode (error, startup
timeout, RTF violation) is retried once with the same seed. An episode that still cannot keep real
time is recorded as `rtf_violation` and counts as a failure; three in a row on one stack stop the
run, because that points at the machine rather than one heavy scene.
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ISAAC_REPO = HERE.parents[2]

ATOMIC_SEEN = [
    "CheesyBread", "CloseDishwasher", "CloseElectricKettleLid", "CloseFridge", "CloseFridgeDrawer",
    "CloseOven", "CloseStandMixerHead", "CloseToasterOvenDoor", "CoffeeServeMug", "NavigateKitchen",
    "OpenDishwasher", "OpenDrawer", "OpenFridge", "OpenFridgeDrawer", "OpenToasterOvenDoor",
    "PackDessert", "PickPlaceCounterToOven", "PickPlaceCounterToSink",
    "PickPlaceCounterToStandMixer", "PickPlaceCounterToStove", "PickPlaceStoveToCounter",
    "SlideDishwasherRack", "SlideToasterOvenRack", "TurnOnToaster", "TurnSinkSpout",
]
COMPOSITE_SEEN = [
    "BoilCorn", "BreadAndCheese", "ChooseMeasuringCup", "CleanBlenderJug", "CoolBakedCake",
    "DrawerCakeSort", "DryDishes", "DumpLeftovers", "LoadDishwasher", "PortionPeaches",
    "ServeWarmCroissant", "ShakePan", "StackBowlsInSink", "TiltPan", "WipeTable",
]
COMPOSITE_UNSEEN = [
    "CupcakeCleanup", "PastryDisplay", "BoilEggs", "PrepareBroilingStation", "BreadSetupSlicing",
    "ClearCuttingBoard", "OrganizeVegetables", "DessertAssembly", "MeatSkewerAssembly", "RotatePan",
]
SPLITS = {"Atomic-Seen": ATOMIC_SEEN, "Composite-Seen": COMPOSITE_SEEN,
          "Composite-Unseen": COMPOSITE_UNSEEN}
HORIZON_STEPS = {"Atomic-Seen": 40 * 200, "Composite-Seen": 180 * 200,
                 "Composite-Unseen": 180 * 200}  # 200 Hz simulation steps
SPLIT_OF = {task: split for split, tasks in SPLITS.items() for task in tasks}

POLICY_PORT = 5550
DEPLOY_READY_LINE = "G1Deploy object created successfully!"
DEPLOY_READY_TIMEOUT_S = 900  # the first run on a GPU builds the TensorRT engines
SIM_SETUP_TIMEOUT_S = 600
EPISODE_SLACK_S = 300  # startup and teardown on top of the episode's simulated time
MAX_CONSECUTIVE_RTF_VIOLATIONS = 3


def result_path(out_dir, task, episode):
    return out_dir / "results" / f"{task}__{episode:02d}.json"


def planned_episodes(tasks, episodes):
    return [(task, episode) for episode in range(episodes) for task in tasks]


# ---------------------------------------------------------------------------------------------
# One stack (runs inside its network namespace)
# ---------------------------------------------------------------------------------------------


def start(command, log_file, cwd=None, env=None):
    """Start a process in its own process group, logging to log_file."""
    return subprocess.Popen(command, cwd=cwd, env=env, stdout=open(log_file, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)


def stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def wait_for(condition, timeout, what, process=None):
    deadline = time.monotonic() + timeout
    while not condition():
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"{what}: process exited with code {process.returncode}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"{what}: timed out after {timeout:.0f} s")
        time.sleep(0.2)


def port_open(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def run_attempt(args, task, episode, attempt_dir, base_env):
    """One attempt of one episode. Returns sim_episode.py's result dict."""
    shutil.rmtree(attempt_dir, ignore_errors=True)  # an interrupted run leaves stale files here
    attempt_dir.mkdir(parents=True)
    deploy_dir = args.gear_repo / "gear_sonic_deploy"
    sim = deploy = inference = None
    try:
        # The simulator thread sets the real-time factor; it can be pinned to a fast core.
        pin = ["taskset", "-c", str(args.sim_cpu)] if args.sim_cpu is not None else []
        sim = start(pin + [str(args.sim_python), "-u", str(HERE / "sim_episode.py"), "--task", task,
                     "--episode", str(episode),
                     "--horizon-steps", str(HORIZON_STEPS[SPLIT_OF[task]]),
                     "--out-dir", str(attempt_dir)] + (["--video"] if episode < args.videos_per_task else []),
                    attempt_dir / "sim.log", env=base_env)
        instruction_file = attempt_dir / "instruction.txt"
        wait_for(instruction_file.exists, SIM_SETUP_TIMEOUT_S, "scene setup", sim)

        # SONIC's bundled Cyclone DDS goes first: scripts/setup_env.sh also puts ROS's libddsc
        # on the path where ROS is installed, and mixing the two corrupts the heap.
        dds_libs = deploy_dir / "thirdparty/unitree_sdk2/thirdparty/lib/x86_64"
        deploy_env = dict(base_env, LD_LIBRARY_PATH=f"{dds_libs}:{base_env.get('LD_LIBRARY_PATH', '')}")
        deploy = start(["target/release/g1_deploy_onnx_ref", "lo", "policy/release/model_decoder.onnx",
                        "reference/example/", "--obs-config", "policy/release/observation_config.yaml",
                        "--encoder-file", "policy/release/model_encoder.onnx",
                        "--planner-file", "planner/target_vel/V2/planner_sonic.onnx",
                        "--input-type", "zmq_manager", "--output-type", "all",
                        "--zmq-host", "localhost", "--disable-crc-check"],
                       attempt_dir / "deploy.log", cwd=deploy_dir, env=deploy_env)
        inference = start([str(args.groot_python), "-u",
                           str(args.gear_repo / "gear_sonic/scripts/run_vla_inference.py"),
                           "--host", "localhost", "--port", str(POLICY_PORT),
                           "--prompt", instruction_file.read_text(),
                           "--embodiment-tag", "unitree_g1_sonic"],
                          attempt_dir / "inference.log", env=base_env)
        deploy_log = attempt_dir / "deploy.log"
        wait_for(lambda: DEPLOY_READY_LINE in deploy_log.read_text(errors="replace"),
                 DEPLOY_READY_TIMEOUT_S, "SONIC deploy", deploy)
        (attempt_dir / "deploy_ready").touch()
        sim.wait(timeout=HORIZON_STEPS[SPLIT_OF[task]] / 200 + EPISODE_SLACK_S)
    except Exception as error:  # the attempt failed outside sim_episode.py
        if not (attempt_dir / "result.json").exists():
            (attempt_dir / "result.json").write_text(json.dumps(
                dict(task=task, episode=episode, outcome="error",
                     error=f"{type(error).__name__}: {error}")))
    finally:
        for process in (inference, deploy, sim):
            stop(process)
    return json.loads((attempt_dir / "result.json").read_text())


def run_stack(args):
    """Serve the checkpoint on this stack's GPU and run its shard of the episodes."""
    out_dir = args.out_dir
    # The namespace has no network: the PolicyServer must load from the local Hugging Face
    # cache, and GROOT_PATCH_MISTRAL stops transformers' tokenizer check from calling the Hub.
    base_env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="egl",
                    MUJOCO_EGL_DEVICE_ID="0", HF_HUB_OFFLINE="1", GROOT_PATCH_MISTRAL="1",
                    PYTHONPATH=os.pathsep.join(
                        [str(args.gear_repo), str(ISAAC_REPO), os.environ.get("PYTHONPATH", "")]))
    server = start([str(args.groot_python), str(ISAAC_REPO / "gr00t/eval/run_gr00t_server.py"),
                    "--model-path", str(args.checkpoint), "--embodiment-tag", "UNITREE_G1_SONIC",
                    "--device", "cuda", "--host", "127.0.0.1", "--port", str(POLICY_PORT),
                    "--strict"],
                   out_dir / "logs" / f"policy_server_{args.shard}_gpu{args.gpu}.log", env=base_env)
    try:
        wait_for(lambda: port_open(POLICY_PORT), 900, "policy server", server)
        episodes = planned_episodes(args.tasks, args.episodes)[args.shard::args.num_shards]
        consecutive_rtf_violations = 0
        for task, episode in episodes:
            final = result_path(out_dir, task, episode)
            if final.exists():
                continue
            if (out_dir / "STOP").exists():
                return 1
            for attempt in (1, 2):
                attempt_dir = out_dir / "episodes" / task / f"{episode:02d}" / f"attempt_{attempt}"
                result = run_attempt(args, task, episode, attempt_dir, base_env)
                if result["outcome"] not in ("error", "rtf_violation"):
                    break
            result["attempts"] = attempt
            final.write_text(json.dumps(result, indent=2))
            # A scene whose physics is too heavy for real time fails both attempts; it is recorded
            # (never as a success) and the run goes on. Several in a row on one stack point at the
            # machine instead, and stop the run.
            if result["outcome"] == "rtf_violation":
                consecutive_rtf_violations += 1
                if consecutive_rtf_violations >= MAX_CONSECUTIVE_RTF_VIOLATIONS:
                    (out_dir / "STOP").write_text(
                        f"stack {args.shard}: {consecutive_rtf_violations} episodes in a row could "
                        f"not keep real time; last: {task} episode {episode}: {result.get('error')}\n")
                    return 1
            else:
                consecutive_rtf_violations = 0
            print(f"[stack {args.shard} gpu{args.gpu}] {task} {episode}: {result['outcome']} "
                  f"(rtf {result.get('rtf')})", flush=True)
        return 0
    finally:
        stop(server)


# ---------------------------------------------------------------------------------------------
# Launch and summary
# ---------------------------------------------------------------------------------------------


def run(args):
    out_dir = args.out_dir
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    if (out_dir / "STOP").exists():
        sys.exit(f"{out_dir / 'STOP'} exists: fix the cause, delete it, then rerun.")
    gpus = [int(gpu) for gpu in args.gpus.split(",")]
    stacks = []
    for shard, gpu in enumerate(gpus):
        stack_command = [
            sys.executable, str(Path(__file__).resolve()), "stack", "--gpu", str(gpu),
            "--shard", str(shard), "--num-shards", str(len(gpus)),
            "--checkpoint", str(args.checkpoint), "--out-dir", str(out_dir),
            "--gear-repo", str(args.gear_repo), "--sim-python", str(args.sim_python),
            "--groot-python", str(args.groot_python), "--episodes", str(args.episodes),
            "--videos-per-task", str(args.videos_per_task), "--tasks", *args.tasks,
        ]
        # A private loopback per stack; the stack runs on the cores near its GPU.
        cpus = gpu_local_cpus(gpu)
        if args.sim_cpus:
            stack_command += ["--sim-cpu", args.sim_cpus.split(",")[shard]]
            # Keep the stack's other processes (policy server, deploy, inference) off every
            # simulator core, so nothing preempts a simulator.
            sim_cpus = {int(cpu) for cpu in args.sim_cpus.split(",")}
            cpus = ",".join(str(cpu) for cpu in parse_cpu_list(cpus) if cpu not in sim_cpus)
        command = ["unshare", "-rn", "bash", "-c", 'ip link set lo up && exec "$@"', "--",
                   "taskset", "-c", cpus, *stack_command]
        stacks.append(start(command, out_dir / "logs" / f"stack_{shard}_gpu{gpu}.log"))
    codes = [stack.wait() for stack in stacks]
    summarize(args)
    if (out_dir / "STOP").exists():
        sys.exit(f"Run stopped: {(out_dir / 'STOP').read_text().strip()}")
    sys.exit(max(codes))


def parse_cpu_list(text):
    """'0-3,8' -> [0, 1, 2, 3, 8]"""
    cpus = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        cpus.extend(range(int(first), int(last or first) + 1))
    return cpus


def gpu_local_cpus(gpu):
    bus_id = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=pci.bus_id", "--format=csv,noheader"],
        text=True).strip().lower()
    return Path(f"/sys/bus/pci/devices/{bus_id[4:]}/local_cpulist").read_text().strip()


def summarize(args):
    results = [json.loads(path.read_text()) for path in sorted((args.out_dir / "results").glob("*.json"))]
    scored = [r for r in results if r["outcome"] in ("success", "timeout", "fall")]
    slow = [r for r in scored if r.get("rtf", 1.0) < 0.97]  # sync_eval.py results have no RTF
    if slow:  # sim_episode.py raises on these, so this means the results were tampered with
        sys.exit(f"{len(slow)} results have RTF < 0.97; refusing to report a score.")
    planned = planned_episodes(args.tasks, args.episodes)
    by_task = defaultdict(list)
    for r in results:
        by_task[r["task"]].append(r)
    counts = defaultdict(int)
    for r in results:
        counts[r["outcome"]] += 1
    lines = [f"{len(results)}/{len(planned)} planned episodes finished; "
             + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    for split, tasks in SPLITS.items():
        tasks = [t for t in tasks if t in args.tasks]
        if not tasks:
            continue
        successes = sum(r["outcome"] == "success" for t in tasks for r in by_task[t])
        lines.append(f"\n{split}: {successes}/{len(tasks) * args.episodes} "
                     f"({100 * successes / (len(tasks) * args.episodes):.1f}%)")
        for task in tasks:
            done = by_task[task]
            lines.append(f"  {task:32s} {sum(r['outcome'] == 'success' for r in done):3d}/"
                         f"{args.episodes}  (finished {len(done)})")
    violations = sorted(f"{r['task']} {r['episode']}" for r in results if r["outcome"] == "rtf_violation")
    if violations:
        lines.append(f"\nNot real time (counted as failures): {len(violations)}: " + ", ".join(violations))
    total = sum(r["outcome"] == "success" for r in results)
    lines.append(f"\nOverall: {total}/{len(planned)} ({100 * total / len(planned):.1f}%), "
                 "unfinished episodes count as failures")
    lines.append("MuJoCo: " + ", ".join(sorted({r["mujoco"] for r in results if "mujoco" in r})))
    timed = [r for r in scored if "rtf" in r]
    if timed:
        lines.append(f"RTF: mean {sum(r['rtf'] for r in timed) / len(timed):.3f}, "
                     f"lowest 1 s window {min(r['rtf_min_window'] for r in timed):.3f}")
    text = "\n".join(lines)
    (args.out_dir / "summary.txt").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "stack", "summarize"):
        sub = commands.add_parser(name)
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--tasks", nargs="+", default=ATOMIC_SEEN + COMPOSITE_SEEN + COMPOSITE_UNSEEN)
        sub.add_argument("--episodes", type=int, default=30, help="episodes per task")
        if name == "summarize":
            continue
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--gear-repo", type=Path, required=True,
                         help="GR00T-WholeBodyControl checkout with a built gear_sonic_deploy")
        sub.add_argument("--sim-python", type=Path, required=True,
                         help="Python with robocasa, robosuite and gear_sonic")
        sub.add_argument("--groot-python", type=Path, required=True,
                         help="Python of this repo's environment with gear_sonic[inference] "
                              "deps, for the PolicyServer and run_vla_inference.py")
        sub.add_argument("--videos-per-task", type=int, default=1,
                         help="record an ego-view video for the first N episodes of each task")
        if name == "run":
            sub.add_argument("--sim-cpus", default=None,
                             help="comma-separated CPU ids, one per stack, to pin each simulator to "
                                  "(e.g. the performance cores of a hybrid CPU)")
            sub.add_argument("--gpus", required=True,
                             help="comma-separated GPU ids, one stack each; repeat an id for "
                                  "several stacks on one GPU")
        else:
            sub.add_argument("--gpu", type=int, required=True)
            sub.add_argument("--shard", type=int, required=True)
            sub.add_argument("--num-shards", type=int, required=True)
            sub.add_argument("--sim-cpu", type=int, default=None)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "stack":
        sys.exit(run_stack(args))
    else:
        summarize(args)


if __name__ == "__main__":
    main()
