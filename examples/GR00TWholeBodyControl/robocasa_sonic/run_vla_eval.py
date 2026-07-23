"""Run reliable sequential RoboCasa evaluations for a SONIC latent VLA policy."""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import traceback


EPISODE_MODULE = "examples.GR00TWholeBodyControl.robocasa_sonic.episode"
STACK_PROCESS_MARKERS = (
    "g1_deploy_onnx_ref",
    "gear_sonic/scripts/run_vla_inference.py",
    EPISODE_MODULE,
)


def log(message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def timestamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def atomic_write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def git_metadata(repo):
    def run(*command):
        result = subprocess.run(
            command,
            cwd=repo,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "path": str(repo),
        "head": run("git", "rev-parse", "HEAD"),
        "status": run("git", "status", "--short"),
    }


def port_is_free(port):
    sock = socket.socket()
    try:
        sock.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def stack_ports(args):
    return (args.camera_port, args.action_zmq_port, args.state_zmq_port, args.keyboard_port)


def wait_for_stack_ports(args, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        busy = [port for port in stack_ports(args) if not port_is_free(port)]
        if not busy:
            return True, []
        time.sleep(1.0)
    return False, [port for port in stack_ports(args) if not port_is_free(port)]


def policy_server_is_reachable(host, port, timeout=3.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def matching_stack_pids():
    result = subprocess.run(
        ["ps", "-eo", "pid=,stat=,args="],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        return []

    current_pid = os.getpid()
    matches = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        try:
            pid = int(fields[0])
        except ValueError:
            continue
        process_state, command = fields[1], fields[2]
        if pid == current_pid or process_state.startswith("Z"):
            continue
        if any(marker in command for marker in STACK_PROCESS_MARKERS):
            matches.append(pid)
    return sorted(set(matches))


def cleanup_stale_stack():
    pids = matching_stack_pids()
    if not pids:
        return
    log(f"stopping stale eval stack processes: {pids}")
    for sig, delay in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 1.0)):
        for pid in matching_stack_pids():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(delay)


def update_shared_quota(path, callback):
    with path.open("r+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        state = json.load(handle)
        result = callback(state)
        handle.seek(0)
        json.dump(state, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())
        return result


def claim_shared_slot(args):
    if args.shared_quota_file is None:
        return None

    def claim(state):
        worker = str(os.getpid())
        if worker in state["claims"]:
            raise RuntimeError(f"worker {worker} already owns a shared quota slot")
        if len(state["accepted"]) + len(state["claims"]) >= int(state["target"]):
            return None
        slot = int(state["next_slot"])
        state["next_slot"] = slot + 1
        state["claims"][worker] = {"slot": slot, "claimed_at": time.time()}
        return slot

    return update_shared_quota(args.shared_quota_file, claim)


def finish_shared_slot(args, slot, accepted_info=None):
    if args.shared_quota_file is None:
        return

    def finish(state):
        claim = state["claims"].pop(str(os.getpid()), None)
        if claim is None or int(claim["slot"]) != int(slot):
            raise RuntimeError(f"shared quota slot {slot} is not owned by this worker")
        if accepted_info is not None:
            state["accepted"].append(
                {
                    "slot": int(slot),
                    "worker_pid": os.getpid(),
                    "success": bool(accepted_info.get("success")),
                    "completed_at": time.time(),
                }
            )

    update_shared_quota(args.shared_quota_file, finish)


class LoggedProcess:
    def __init__(self, name, command, log_path, cwd=None, env=None):
        self.name = name
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = log_path.open("wb", buffering=0)
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=self.stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    @property
    def pid(self):
        return self.process.pid

    def poll(self):
        return self.process.poll()

    def wait(self, timeout=None):
        return self.process.wait(timeout=timeout)

    def stop(self, timeout=5.0):
        if self.process.poll() is not None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def close(self):
        self.stream.close()


def log_tail(path, byte_count=50000):
    try:
        with path.open("rb") as file:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            file.seek(max(0, size - byte_count))
            return file.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def wait_for_log(process, needles, timeout):
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        return_code = process.poll()
        if return_code is not None:
            return False, f"{process.name} exited with code {return_code}"
        text = log_tail(process.log_path)
        for needle in needles:
            if needle in text:
                elapsed = time.monotonic() - started
                return True, f"matched {needle!r} after {elapsed:.1f}s"
        time.sleep(0.5)
    return False, f"{process.name} readiness timed out after {timeout:.1f}s"


def relative(path, root):
    return str(path.relative_to(root))


def next_attempt_index(episode_dir):
    indices = []
    for path in episode_dir.glob("attempt_*"):
        try:
            indices.append(int(path.name.rsplit("_", 1)[1]))
        except ValueError:
            pass
    return max(indices, default=0) + 1


def build_deploy_command(args):
    deploy_dir = args.gear_repo / "gear_sonic_deploy"
    executable = deploy_dir / "target/release/g1_deploy_onnx_ref"
    command = [
        executable,
        "lo",
        "policy/release/model_decoder.onnx",
        "reference/example/",
        "--obs-config",
        "policy/release/observation_config.yaml",
        "--encoder-file",
        "policy/release/model_encoder.onnx",
        "--planner-file",
        "planner/target_vel/V2/planner_sonic.onnx",
        "--input-type",
        "zmq_manager",
        "--output-type",
        "all",
        "--zmq-host",
        "localhost",
        "--zmq-port",
        str(args.action_zmq_port),
        "--zmq-out-port",
        str(args.state_zmq_port),
        "--dds-domain-id",
        str(args.dds_domain_id),
        "--disable-crc-check",
    ]
    shell_command = "source scripts/setup_env.sh >/dev/null 2>&1\nexec " + " ".join(
        shlex.quote(str(value)) for value in command
    )
    return ["bash", "-lc", shell_command], deploy_dir


def build_vla_command(args, prompt=None):
    resolved_prompt = prompt if prompt is not None else args.prompt
    return [
        str(args.inference_python),
        "-u",
        str(args.gear_repo / "gear_sonic/scripts/run_vla_inference.py"),
        "--host",
        args.policy_host,
        "--port",
        str(args.policy_port),
        "--camera-host",
        "localhost",
        "--camera-port",
        str(args.camera_port),
        "--action-zmq-port",
        str(args.action_zmq_port),
        "--state-zmq-port",
        str(args.state_zmq_port),
        "--keyboard-zmq-port",
        str(args.keyboard_port),
        "--prompt",
        resolved_prompt,
        "--embodiment-tag",
        "unitree_g1_sonic",
    ]


def build_episode_command(args, result_file, video_file, trace_file):
    command = [
        str(args.sim_python),
        "-m",
        EPISODE_MODULE,
        "--environment",
        args.environment,
        "--layout",
        str(args.layout),
        "--style",
        str(args.style),
        "--robot",
        args.robot,
        "--mujoco-solver",
        args.mujoco_solver,
        "--episode-horizon-sec",
        str(args.episode_horizon_sec),
        "--result-file",
        str(result_file),
        "--video-file",
        str(video_file),
        "--trace-file",
        str(trace_file),
        "--instruction-file",
        str(result_file.parent / "instruction.json"),
        "--deploy-ready-file",
        str(result_file.parent / "deploy_ready"),
        "--deploy-ready-timeout-sec",
        str(args.deploy_timeout_sec),
        "--vla-camera-port",
        str(args.camera_port),
        "--keyboard-port",
        str(args.keyboard_port),
        "--state-zmq-port",
        str(args.state_zmq_port),
        "--dds-domain-id",
        str(args.dds_domain_id),
        "--vla-camera-width",
        str(args.camera_width),
        "--vla-camera-height",
        str(args.camera_height),
        "--vla-camera-hz",
        str(args.camera_hz),
        "--protocol-timeout-sec",
        str(args.protocol_timeout_sec),
        "--init-ramp-sec",
        str(args.init_ramp_sec),
        "--initial-pose-hold-sec",
        str(args.initial_pose_hold_sec),
        "--success-check-hz",
        str(args.success_check_hz),
        "--rtf-log",
        "--os-exit-after-eval",
    ]
    return command


def stack_environment(args):
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join((str(args.gear_repo), str(args.isaac_repo), str(args.robocasa_repo)))
    if existing_pythonpath:
        env["PYTHONPATH"] += os.pathsep + existing_pythonpath
    env["PYTHONUNBUFFERED"] = "1"
    return env


def deploy_environment(args):
    env = stack_environment(args)
    if args.deploy_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.deploy_gpu)
    return env


def episode_environment(args):
    env = stack_environment(args)
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"
    if args.sim_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.sim_gpu)
        env["MUJOCO_EGL_DEVICE_ID"] = str(args.sim_gpu)
    return env


def classify_result(info, result_file, video_file):
    if info.get("worker_rc") != 0:
        return "infra_worker_exit"
    if not result_file.is_file():
        return "infra_no_result"
    try:
        summary = json.loads(result_file.read_text())
        results = summary["results"]
        if len(results) != 1:
            raise ValueError(f"expected one result, found {len(results)}")
        result = results[0]
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        info["result_error"] = repr(error)
        return "infra_invalid_result"

    info["episode_result"] = result
    if result.get("engaged") is not True:
        return "infra_not_engaged"
    if result.get("has_gains") is not True:
        return "infra_no_gains"
    if (result.get("steps") or 0) <= 0:
        return "infra_no_steps"
    if (result.get("video_frames") or 0) <= 0:
        return "infra_no_video_frames"
    if not video_file.is_file() or video_file.stat().st_size == 0:
        return "infra_no_video"
    if str(result.get("error", "")).startswith("simulator_step:"):
        return "infra_simulator_step"
    if str(result.get("error", "")).startswith("command_stream:"):
        return "infra_command_stream"
    return "accepted"


def wait_for_instruction(process, path, timeout):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                instruction = str(payload["instruction"]).strip()
                if not instruction:
                    raise ValueError("empty instruction")
                if payload.get("mujoco_solver") != "PGS":
                    raise ValueError(
                        f"expected PGS, found {payload.get('mujoco_solver')!r}"
                    )
                return payload
            except (
                OSError,
                KeyError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ) as error:
                last_error = error
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(
                f"Episode worker exited before instruction readiness with code {return_code}"
            )
        time.sleep(0.1)
    raise TimeoutError(
        f"Episode instruction was not ready within {timeout}s"
        + (f": {last_error!r}" if last_error is not None else "")
    )


def run_attempt(args, run_dir, batch_index, slot_index, attempt_index):
    attempt_dir = (
        run_dir
        / f"batch_{batch_index:03d}"
        / f"episode_{slot_index:03d}"
        / f"attempt_{attempt_index:03d}"
    )
    attempt_dir.mkdir(parents=True, exist_ok=True)
    result_file = attempt_dir / "result.json"
    video_file = attempt_dir / "episode.mp4"
    trace_file = attempt_dir / "control_trace.npz"
    instruction_file = attempt_dir / "instruction.json"
    info = {
        "batch": batch_index,
        "episode": slot_index,
        "attempt": attempt_index,
        "directory": relative(attempt_dir, run_dir),
        "started_at": time.time(),
    }

    deploy = None
    vla = None
    worker = None
    if not args.isolated_stack:
        cleanup_stale_stack()
    ports_ready, busy_ports = wait_for_stack_ports(args, args.port_timeout_sec)
    if not ports_ready:
        info.update(kind="infra_ports_busy", accepted=False, busy_ports=busy_ports)
        return info

    deploy_command, deploy_cwd = build_deploy_command(args)
    try:
        worker = LoggedProcess(
            "episode",
            build_episode_command(args, result_file, video_file, trace_file),
            attempt_dir / "episode.log",
            cwd=Path("/tmp"),
            env=episode_environment(args),
        )
        info["worker_pid"] = worker.pid
        instruction_payload = wait_for_instruction(
            worker,
            instruction_file,
            args.deploy_timeout_sec,
        )
        info["instruction"] = instruction_payload["instruction"]
        info["mujoco_solver"] = instruction_payload["mujoco_solver"]
        info["episode_metadata"] = instruction_payload.get("episode_metadata")
        resolved_prompt = (
            info["instruction"] if args.prompt == "auto" else args.prompt
        )
        info["prompt"] = resolved_prompt

        vla = LoggedProcess(
            "vla",
            build_vla_command(args, resolved_prompt),
            attempt_dir / "vla.log",
            cwd=args.gear_repo,
            env=stack_environment(args),
        )
        info["vla_pid"] = vla.pid
        ready, message = wait_for_log(
            vla,
            ("Starting the policy loop with language prompt",),
            args.vla_timeout_sec,
        )
        info["vla_ready"] = message
        if not ready:
            info.update(kind="infra_vla_not_ready", accepted=False)
            return info

        ready, message = wait_for_log(
            worker,
            ("[sonic-eval] DDS bridge ready",),
            args.deploy_timeout_sec,
        )
        info["worker_ready"] = message
        if not ready:
            info.update(kind="infra_worker_not_ready", accepted=False)
            return info

        deploy = LoggedProcess(
            "deploy",
            deploy_command,
            attempt_dir / "deploy.log",
            cwd=deploy_cwd,
            env=deploy_environment(args),
        )

        info["deploy_pid"] = deploy.pid
        ready, message = wait_for_log(
            deploy,
            ("G1Deploy object created successfully!",),
            args.deploy_timeout_sec,
        )
        info["deploy_process_ready"] = message
        if not ready:
            info.update(kind="infra_deploy_process_not_ready", accepted=False)
            return info

        # MuJoCo must publish LowState before C++ can finish initialization.
        (attempt_dir / "deploy_ready").touch()

        ready, message = wait_for_log(
            deploy,
            ("Init Done",),
            args.deploy_timeout_sec,
        )
        info["deploy_ready"] = message
        if not ready:
            info.update(kind="infra_deploy_not_ready", accepted=False)
            return info

        try:
            info["worker_rc"] = worker.wait(timeout=args.worker_timeout_sec)
        except subprocess.TimeoutExpired:
            info["worker_rc"] = 999
            info["worker_timeout_sec"] = args.worker_timeout_sec
            worker.stop()

        kind = classify_result(info, result_file, video_file)
        info["kind"] = kind
        info["accepted"] = kind == "accepted"
        if info["accepted"]:
            info["success"] = bool(info["episode_result"].get("success"))
            info["result_file"] = relative(result_file, run_dir)
            info["video_file"] = relative(video_file, run_dir)
        return info
    except Exception as error:
        info.update(
            kind="infra_exception",
            accepted=False,
            exception=repr(error),
            traceback=traceback.format_exc(),
        )
        return info
    finally:
        for process in (worker, vla, deploy):
            if process is not None:
                process.stop()
                process.close()
        info["ended_at"] = time.time()
        time.sleep(args.cleanup_settle_sec)


def get_batch(summary, index):
    for batch in summary["batches"]:
        if batch["batch"] == index:
            return batch
    batch = {
        "batch": index,
        "accepted": [],
        "infra_retries": [],
        "successes": 0,
        "success_rate": None,
        "started_at": time.time(),
    }
    summary["batches"].append(batch)
    return batch


def update_totals(summary):
    accepted = [episode for batch in summary["batches"] for episode in batch["accepted"]]
    successes = sum(bool(episode.get("success")) for episode in accepted)
    summary["accepted_episodes"] = len(accepted)
    summary["successes"] = successes
    summary["success_rate"] = successes / len(accepted) if accepted else None
    summary["infra_retries"] = sum(len(batch["infra_retries"]) for batch in summary["batches"])


def config_from_args(args):
    return {
        "isaac_repo": str(args.isaac_repo),
        "robocasa_repo": str(args.robocasa_repo),
        "gear_repo": str(args.gear_repo),
        "policy_host": args.policy_host,
        "policy_port": args.policy_port,
        "policy_request_timeout_ms": args.policy_request_timeout_ms,
        "camera_port": args.camera_port,
        "action_zmq_port": args.action_zmq_port,
        "state_zmq_port": args.state_zmq_port,
        "keyboard_port": args.keyboard_port,
        "dds_domain_id": args.dds_domain_id,
        "isolated_stack": args.isolated_stack,
        "shared_quota_file": str(args.shared_quota_file) if args.shared_quota_file else None,
        "deploy_gpu": args.deploy_gpu,
        "sim_gpu": args.sim_gpu,
        "batches": args.batches,
        "episodes_per_batch": args.episodes_per_batch,
        "environment": args.environment,
        "layout": args.layout,
        "style": args.style,
        "robot": args.robot,
        "prompt": args.prompt,
        "mujoco_solver": args.mujoco_solver,
        "episode_horizon_sec": args.episode_horizon_sec,
        "success_check_hz": args.success_check_hz,
        "camera": {
            "width": args.camera_width,
            "height": args.camera_height,
            "hz": args.camera_hz,
        },
        "startup": {
            "protocol_timeout_sec": args.protocol_timeout_sec,
            "init_ramp_sec": args.init_ramp_sec,
            "initial_pose_hold_sec": args.initial_pose_hold_sec,
        },
    }


def load_or_create_summary(args, run_dir):
    summary_path = run_dir / "run_summary.json"
    config = config_from_args(args)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        previous_config = summary.get("config")
        if previous_config != config:
            changed_keys = {
                key
                for key in set(previous_config or {}) | set(config)
                if (previous_config or {}).get(key) != config.get(key)
            }
            migratable_port_keys = {
                "camera_port",
                "action_zmq_port",
                "state_zmq_port",
                "keyboard_port",
            }
            if (
                args.allow_port_migration_on_resume
                and changed_keys
                and changed_keys <= migratable_port_keys
            ):
                summary.setdefault("config_migrations", []).append(
                    {
                        "migrated_at": time.time(),
                        "kind": "resume_port_migration",
                        "from": {
                            key: previous_config[key] for key in sorted(changed_keys)
                        },
                        "to": {key: config[key] for key in sorted(changed_keys)},
                    }
                )
                summary["config"] = config
            else:
                changed = ", ".join(sorted(changed_keys)) or "unknown"
                raise RuntimeError(
                    f"Cannot resume {run_dir}: command settings differ from "
                    f"run_summary.json (changed: {changed})"
                )
        summary["complete"] = False
        summary["resumed_at"] = time.time()
        summary.pop("error", None)
        summary.pop("traceback", None)
        return summary
    return {
        "version": 1,
        "run_directory": str(run_dir),
        "started_at": time.time(),
        "complete": False,
        "config": config,
        "repositories": {
            "isaac_gr00t": git_metadata(args.isaac_repo),
            "robocasa": git_metadata(args.robocasa_repo),
            "gear_sonic": git_metadata(args.gear_repo),
        },
        "batches": [],
    }


def validate_paths(args):
    required = (
        args.sim_python,
        args.inference_python,
        args.gear_repo / "gear_sonic_deploy/scripts/setup_env.sh",
        args.gear_repo / "gear_sonic_deploy/target/release/g1_deploy_onnx_ref",
        args.gear_repo / "gear_sonic_deploy/policy/release/model_decoder.onnx",
        args.gear_repo / "gear_sonic_deploy/policy/release/model_encoder.onnx",
        args.gear_repo / "gear_sonic_deploy/policy/release/observation_config.yaml",
        args.gear_repo / "gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx",
        args.gear_repo / "gear_sonic/scripts/run_vla_inference.py",
        args.isaac_repo / "examples/GR00TWholeBodyControl/robocasa_sonic/episode.py",
        args.isaac_repo / "examples/GR00TWholeBodyControl/robocasa_sonic/protocol.py",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing eval prerequisites:\n  " + "\n  ".join(missing))
    if args.batches < 1 or args.episodes_per_batch < 1:
        raise ValueError("--batches and --episodes-per-batch must be positive")
    if args.max_attempts_per_episode < 1:
        raise ValueError("--max-attempts-per-episode must be positive")


def acquire_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("w")
    try:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        file.close()
        raise RuntimeError(f"Another SONIC VLA eval owns {path}") from error
    file.write(f"{os.getpid()}\n")
    file.flush()
    return file


def run(args):
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "run_summary.json"
    summary = load_or_create_summary(args, run_dir)
    atomic_write_json(summary_path, summary)

    if not args.isolated_stack:
        cleanup_stale_stack()
    try:
        for batch_index in range(1, args.batches + 1):
            batch = get_batch(summary, batch_index)
            log(f"batch {batch_index}: resuming with {len(batch['accepted'])} accepted episode(s)")
            while True:
                shared_slot = claim_shared_slot(args)
                if args.shared_quota_file is not None and shared_slot is None:
                    break
                if args.shared_quota_file is None and len(batch["accepted"]) >= args.episodes_per_batch:
                    break
                slot_index = len(batch["accepted"]) + 1
                episode_dir = run_dir / f"batch_{batch_index:03d}" / f"episode_{slot_index:03d}"
                first_attempt = next_attempt_index(episode_dir)
                accepted = False
                for attempt_index in range(
                    first_attempt,
                    first_attempt + args.max_attempts_per_episode,
                ):
                    log(f"batch {batch_index} episode {slot_index} attempt {attempt_index}")
                    info = run_attempt(args, run_dir, batch_index, slot_index, attempt_index)
                    if info["accepted"]:
                        if shared_slot is not None:
                            info["shared_quota_slot"] = shared_slot
                        batch["accepted"].append(info)
                        finish_shared_slot(args, shared_slot, info)
                        accepted = True
                        log(
                            f"accepted batch={batch_index} episode={slot_index} "
                            f"success={info['success']}"
                        )
                    else:
                        batch["infra_retries"].append(info)
                        has_another_attempt = (
                            attempt_index < first_attempt + args.max_attempts_per_episode - 1
                        )
                        log(
                            f"{'retrying' if has_another_attempt else 'rejected'} "
                            f"batch={batch_index} episode={slot_index} "
                            f"kind={info['kind']}"
                        )
                    batch["successes"] = sum(
                        bool(episode.get("success")) for episode in batch["accepted"]
                    )
                    batch["success_rate"] = (
                        batch["successes"] / len(batch["accepted"])
                        if batch["accepted"]
                        else None
                    )
                    update_totals(summary)
                    atomic_write_json(summary_path, summary)
                    if accepted:
                        break
                if not accepted:
                    finish_shared_slot(args, shared_slot)
                    raise RuntimeError(
                        f"Batch {batch_index} episode {slot_index} failed to produce a valid "
                        f"rollout after {args.max_attempts_per_episode} attempts"
                    )
            batch["ended_at"] = time.time()
            atomic_write_json(summary_path, summary)

        summary["complete"] = True
        summary["ended_at"] = time.time()
        update_totals(summary)
        atomic_write_json(summary_path, summary)
        log(
            f"complete: {summary['successes']}/{summary['accepted_episodes']} successes, "
            f"{summary['infra_retries']} infrastructure retries"
        )
        return 0
    except BaseException as error:
        summary["complete"] = False
        summary["ended_at"] = time.time()
        summary["error"] = repr(error)
        summary["traceback"] = traceback.format_exc()
        update_totals(summary)
        atomic_write_json(summary_path, summary)
        raise
    finally:
        if not args.isolated_stack:
            cleanup_stale_stack()


def parse_args():
    isaac_repo = Path(__file__).resolve().parents[3]
    workspace = isaac_repo.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-repo", type=Path, default=isaac_repo)
    parser.add_argument("--robocasa-repo", type=Path, default=workspace / "robocasa-dev-sonic-vla")
    parser.add_argument("--gear-repo", type=Path, default=workspace / "GR00T-WholeBodyControl")
    parser.add_argument("--sim-python", type=Path)
    parser.add_argument("--inference-python", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--policy-host", default="localhost")
    parser.add_argument("--policy-port", type=int, default=5550)
    parser.add_argument("--policy-request-timeout-ms", type=int, default=120000)
    parser.add_argument("--deploy-gpu", type=int)
    parser.add_argument("--sim-gpu", type=int)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--episodes-per-batch", type=int, default=1)
    parser.add_argument("--max-attempts-per-episode", type=int, default=1)
    parser.add_argument("--environment", default="CloseStandMixerHead")
    parser.add_argument("--layout", type=int, default=1)
    parser.add_argument("--style", type=int, default=1)
    parser.add_argument("--robot", default="SonicG1")
    parser.add_argument(
        "--prompt",
        default="auto",
        help="Use 'auto' to consume the exact sampled RoboCasa episode instruction.",
    )
    parser.add_argument(
        "--mujoco-solver",
        choices=("PGS",),
        default="PGS",
        help="Closed-loop evaluation is pinned to the RoboCasa PR #212 PGS runtime.",
    )
    parser.add_argument("--episode-horizon-sec", type=float, default=40.0)
    parser.add_argument("--success-check-hz", type=float, default=10.0)
    parser.add_argument("--camera-port", type=int, default=5555)
    parser.add_argument("--action-zmq-port", type=int, default=5556)
    parser.add_argument("--state-zmq-port", type=int, default=5557)
    parser.add_argument("--keyboard-port", type=int, default=5580)
    parser.add_argument("--dds-domain-id", type=int, default=0)
    parser.add_argument("--isolated-stack", action="store_true")
    parser.add_argument(
        "--allow-port-migration-on-resume",
        action="store_true",
        help=(
            "Permit only camera/action/state/keyboard port changes when resuming "
            "an existing run, and record the migration in run_summary.json."
        ),
    )
    parser.add_argument("--shared-quota-file", type=Path)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-hz", type=float, default=30.0)
    parser.add_argument("--protocol-timeout-sec", type=float, default=30.0)
    parser.add_argument("--init-ramp-sec", type=float, default=3.5)
    parser.add_argument("--initial-pose-hold-sec", type=float, default=1.0)
    parser.add_argument("--port-timeout-sec", type=float, default=75.0)
    parser.add_argument("--deploy-timeout-sec", type=float, default=150.0)
    parser.add_argument("--vla-timeout-sec", type=float, default=120.0)
    parser.add_argument("--worker-timeout-sec", type=float, default=380.0)
    parser.add_argument("--cleanup-settle-sec", type=float, default=8.0)
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=Path("/tmp/robocasa-sonic-vla-eval.lock"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.isaac_repo = args.isaac_repo.resolve()
    args.robocasa_repo = args.robocasa_repo.resolve()
    args.gear_repo = args.gear_repo.resolve()
    args.sim_python = Path(
        os.path.abspath(args.sim_python or args.gear_repo / ".venv_sim/bin/python")
    )
    args.inference_python = Path(
        os.path.abspath(args.inference_python or args.gear_repo / ".venv_inference/bin/python")
    )
    args.output_dir = (
        args.output_dir
        or workspace / "sonic_n17_eval" / f"robocasa_sonic_vla_{timestamp()}"
    ).resolve()
    if args.shared_quota_file is not None:
        args.shared_quota_file = args.shared_quota_file.resolve()
    return args


def main():
    args = parse_args()
    validate_paths(args)
    if args.dry_run:
        deploy_command, deploy_cwd = build_deploy_command(args)
        sample_dir = args.output_dir / "batch_001/episode_001/attempt_001"
        print(json.dumps(config_from_args(args), indent=2, sort_keys=True))
        print(f"deploy cwd: {deploy_cwd}")
        print(f"deploy: {shlex.join(str(value) for value in deploy_command)}")
        print(
            "vla: "
            + shlex.join(
                build_vla_command(args, "<sampled RoboCasa episode instruction>")
            )
        )
        print(
            "episode: "
            + shlex.join(
                build_episode_command(
                    args,
                    sample_dir / "result.json",
                    sample_dir / "episode.mp4",
                    sample_dir / "control_trace.npz",
                )
            )
        )
        return 0

    if not policy_server_is_reachable(args.policy_host, args.policy_port):
        raise RuntimeError(
            f"Policy server is not reachable at {args.policy_host}:{args.policy_port}"
        )

    lock = acquire_lock(args.lock_file)
    try:
        return run(args)
    finally:
        lock.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("interrupted")
        sys.exit(130)
