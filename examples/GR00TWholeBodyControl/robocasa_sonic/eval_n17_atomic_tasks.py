#!/usr/bin/env python3
"""Run closed-loop GR00T N1.7 evaluation on selected RoboCasa atomic tasks.

The evaluator discovers the canonical atomic-task catalog from RoboCasa,
supports a unified task selector, pins the simulator to MuJoCo PGS, and uses
the exact language instruction produced by each sampled episode.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import textwrap
import time
import traceback
from typing import Any


SCRIPT_PATH = Path(__file__).resolve()
ISAAC_REPO_DEFAULT = SCRIPT_PATH.parents[3]
DEFAULT_TASKS = ("OpenDrawer", "PickPlaceCounterToStove")
MUJOCO_SOLVER = "PGS"


@dataclass(frozen=True)
class AtomicTask:
    name: str
    dataset_horizon: int | None
    environment_module: str
    excluded_layouts: tuple[int, ...]
    excluded_styles: tuple[int, ...]


@dataclass(frozen=True)
class PipelineSpec:
    index: int
    policy_gpu: int
    deploy_gpu: int
    sim_gpu: int
    policy_port: int
    camera_port: int
    action_zmq_port: int
    state_zmq_port: int
    keyboard_port: int
    dds_domain_id: int


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def python_has_inference_runtime(python: Path) -> bool:
    if not python.is_file():
        return False
    result = subprocess.run(
        [
            str(python),
            "-c",
            "import numpy; import tyro; import zmq",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def git_metadata(repo: Path) -> dict[str, str | None]:
    def run(*command: str) -> str | None:
        result = subprocess.run(
            command,
            cwd=repo,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "path": str(repo),
        "head": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "branch", "--show-current"),
        "status": run("git", "status", "--short"),
    }


def checkpoint_files_are_complete(checkpoint: Path) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for name in ("config.json", "processor_config.json"):
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
    model_files = list(checkpoint.glob("model*.safetensors"))
    if not model_files or any(path.stat().st_size == 0 for path in model_files):
        missing.append("non-empty model*.safetensors")
    return not missing, missing


def _hardlink_or_copy(source: str, destination: str) -> str:
    source_path = Path(source).resolve()
    try:
        os.link(source_path, destination)
    except OSError:
        shutil.copy2(source_path, destination)
    return destination


def snapshot_checkpoint(source: Path, destination: Path) -> Path:
    """Pin model files so checkpoint retention cannot remove an active eval."""
    complete, _ = checkpoint_files_are_complete(destination)
    if complete:
        manifest_path = destination / "snapshot_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(
                f"Complete snapshot has no provenance manifest: {destination}"
            )
        manifest_source = Path(read_json(manifest_path)["source_checkpoint"]).resolve()
        if manifest_source != source.resolve():
            raise RuntimeError(
                f"Snapshot source mismatch: {manifest_source} != {source.resolve()}"
            )
        return destination
    if destination.exists():
        raise FileExistsError(f"Incomplete checkpoint snapshot exists: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".checkpoint_snapshot.tmp-", dir=destination.parent)
    )
    try:
        for source_path in source.iterdir():
            destination_path = temporary / source_path.name
            if source_path.name == "processor" and source_path.is_dir():
                shutil.copytree(
                    source_path,
                    destination_path,
                    symlinks=False,
                    copy_function=_hardlink_or_copy,
                )
            elif source_path.is_file() or source_path.is_symlink():
                if source_path.suffix in {".json", ".safetensors"}:
                    _hardlink_or_copy(str(source_path), str(destination_path))
        atomic_write_json(
            temporary / "snapshot_manifest.json",
            {
                "source_checkpoint": str(source),
                "created_at": now_iso(),
                "method": "hardlink_with_copy_fallback",
            },
        )
        complete, missing = checkpoint_files_are_complete(temporary)
        if not complete:
            raise FileNotFoundError(
                f"Checkpoint snapshot is incomplete; missing: {', '.join(missing)}"
            )
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def redirect_snapshot_backbone(snapshot: Path, backbone_model_path: Path) -> None:
    """Point snapshot-local model and processor configs at a local backbone.

    Snapshot JSON files may initially be hardlinks to the training checkpoint.
    atomic_write_json replaces each file instead of editing it in place, so the
    source checkpoint remains byte-for-byte unchanged.
    """
    backbone_source = backbone_model_path.resolve()
    # GR00T N1.7 currently selects Qwen3Backbone by looking for the literal
    # "nvidia/Cosmos-Reason2" in config.model_name. Keep that upstream
    # contract while loading only local files through a snapshot-local alias.
    backbone_alias = snapshot / "backbone_alias" / "nvidia" / "Cosmos-Reason2-2B"
    backbone_alias.parent.mkdir(parents=True, exist_ok=True)
    if backbone_alias.is_symlink():
        if backbone_alias.resolve() != backbone_source:
            raise RuntimeError(
                f"Backbone alias target mismatch: {backbone_alias.resolve()} "
                f"!= {backbone_source}"
            )
    elif backbone_alias.exists():
        raise FileExistsError(f"Backbone alias path already exists: {backbone_alias}")
    else:
        backbone_alias.symlink_to(backbone_source, target_is_directory=True)
    backbone = str(backbone_alias)
    config_path = snapshot / "config.json"
    processor_config_path = snapshot / "processor_config.json"
    manifest_path = snapshot / "snapshot_manifest.json"

    config = read_json(config_path)
    processor_config = read_json(processor_config_path)
    processor_kwargs = processor_config.get("processor_kwargs")
    if not isinstance(processor_kwargs, dict):
        raise ValueError(
            f"processor_config.json has no processor_kwargs mapping: {processor_config_path}"
        )

    previous_model_name = config.get("model_name")
    previous_processor_model_name = processor_kwargs.get("model_name")
    config["model_name"] = backbone
    processor_kwargs["model_name"] = backbone
    atomic_write_json(config_path, config)
    atomic_write_json(processor_config_path, processor_config)

    manifest = read_json(manifest_path)
    existing_override = manifest.get("backbone_override")
    if not isinstance(existing_override, dict):
        existing_override = {}
    manifest["backbone_override"] = {
        "local_path": str(backbone_source),
        "config_alias": backbone,
        "checkpoint_config_model_name": existing_override.get(
            "checkpoint_config_model_name", previous_model_name
        ),
        "checkpoint_processor_model_name": existing_override.get(
            "checkpoint_processor_model_name", previous_processor_model_name
        ),
        "updated_at": now_iso(),
    }
    atomic_write_json(manifest_path, manifest)


def stack_pythonpath(args: argparse.Namespace) -> str:
    paths = [
        args.gear_repo,
        args.isaac_repo,
        args.robocasa_repo,
        args.robosuite_repo,
    ]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        return os.pathsep.join([*(str(path) for path in paths), existing])
    return os.pathsep.join(str(path) for path in paths)


def discover_atomic_tasks(args: argparse.Namespace) -> dict[str, AtomicTask]:
    """Discover atomic tasks from the checked-out RoboCasa dataset registry."""
    discovery = textwrap.dedent(
        """
        import json
        import robocasa  # noqa: F401
        from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
        from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS

        payload = []
        for name, metadata in ATOMIC_TASK_DATASETS.items():
            cls = REGISTERED_KITCHEN_ENVS.get(name)
            payload.append(
                {
                    "name": name,
                    "dataset_horizon": metadata.get("horizon"),
                    "registered": cls is not None,
                    "environment_module": cls.__module__ if cls is not None else "",
                    "excluded_layouts": list(getattr(cls, "EXCLUDE_LAYOUTS", []))
                    if cls is not None
                    else [],
                    "excluded_styles": list(getattr(cls, "EXCLUDE_STYLES", []))
                    if cls is not None
                    else [],
                }
            )
        print("ATOMIC_TASK_CATALOG=" + json.dumps(payload, sort_keys=True))
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = stack_pythonpath(args)
    result = subprocess.run(
        [str(args.sim_python), "-c", discovery],
        cwd=args.robocasa_repo,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Failed to discover RoboCasa atomic tasks:\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    prefix = "ATOMIC_TASK_CATALOG="
    payload_line = next(
        (line for line in reversed(result.stdout.splitlines()) if line.startswith(prefix)),
        None,
    )
    if payload_line is None:
        raise RuntimeError(
            "Atomic task discovery produced no catalog marker:\n" + result.stdout
        )
    payload = json.loads(payload_line.removeprefix(prefix))
    unregistered = [item["name"] for item in payload if not item["registered"]]
    if unregistered:
        raise RuntimeError(
            "RoboCasa dataset registry contains unregistered atomic environments: "
            + ", ".join(unregistered)
        )
    return {
        item["name"]: AtomicTask(
            name=item["name"],
            dataset_horizon=(
                int(item["dataset_horizon"])
                if item["dataset_horizon"] is not None
                else None
            ),
            environment_module=item["environment_module"],
            excluded_layouts=tuple(int(value) for value in item["excluded_layouts"]),
            excluded_styles=tuple(int(value) for value in item["excluded_styles"]),
        )
        for item in payload
    }


def resolve_task_selection(
    raw_values: list[str],
    catalog: dict[str, AtomicTask],
) -> list[AtomicTask]:
    values: list[str] = []
    for raw in raw_values:
        values.extend(part.strip() for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("--tasks must select at least one atomic task")
    if any(value.lower() == "all" for value in values):
        if len(values) != 1:
            raise ValueError("--tasks all cannot be combined with explicit task names")
        return list(catalog.values())

    canonical_by_lower = {name.lower(): name for name in catalog}
    selected: list[AtomicTask] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for value in values:
        canonical = canonical_by_lower.get(value.lower())
        if canonical is None:
            unknown.append(value)
            continue
        if canonical not in seen:
            seen.add(canonical)
            selected.append(catalog[canonical])
    if unknown:
        raise ValueError(
            "Unknown or non-atomic RoboCasa task(s): "
            + ", ".join(unknown)
            + ". Use --list-tasks to inspect the canonical catalog."
        )
    return selected


def validate_robocasa_pr212(args: argparse.Namespace) -> None:
    required_snippets = {
        args.robocasa_repo / "robocasa/environments/kitchen/kitchen.py": (
            "mujoco_solver",
            '_MUJOCO_SOLVER_XML_NAMES',
        ),
        args.robocasa_repo
        / "robocasa/environments/kitchen/atomic/kitchen_pick_place.py": (
            "try_to_place_in_kwargs",
            '"side": "front"',
        ),
        args.robocasa_repo / "robocasa/scripts/collect_sonic_demos.py": (
            'SONIC_MUJOCO_SOLVER = "PGS"',
            "mjSOL_PGS",
        ),
    }
    missing: list[str] = []
    for path, snippets in required_snippets.items():
        if not path.is_file():
            missing.append(str(path))
            continue
        text = path.read_text(encoding="utf-8")
        for snippet in snippets:
            if snippet not in text:
                missing.append(f"{path}: {snippet!r}")
    if missing:
        raise RuntimeError(
            "RoboCasa checkout lacks required PR #212 PGS/PickPlace support:\n  "
            + "\n  ".join(missing)
        )


def summary_is_complete(
    path: Path,
    *,
    task: AtomicTask,
    expected_episodes: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        summary = read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    if summary.get("complete") is not True:
        return False
    if int(summary.get("accepted_episodes", -1)) != expected_episodes:
        return False
    config = summary.get("config") or {}
    return (
        config.get("environment") == task.name
        and config.get("prompt") == "auto"
        and config.get("mujoco_solver") == MUJOCO_SOLVER
        and config.get("robot") == "SonicG1"
    )


def port_is_free(port: int) -> bool:
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def wait_for_policy_server(
    process: subprocess.Popen[bytes],
    port: int,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(
                f"Policy server exited before readiness with code {return_code}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0):
                return
        except OSError:
            time.sleep(1.0)
    raise TimeoutError(f"Policy server did not listen on port {port} within {timeout}s")


def stop_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def closed_loop_command(
    args: argparse.Namespace,
    pipeline: PipelineSpec,
    task: AtomicTask,
    task_output: Path,
) -> list[str]:
    command = [
        str(args.sim_python),
        "-m",
        "examples.GR00TWholeBodyControl.robocasa_sonic.run_vla_eval",
        "--isaac-repo",
        str(args.isaac_repo),
        "--robocasa-repo",
        str(args.robocasa_repo),
        "--gear-repo",
        str(args.gear_repo),
        "--sim-python",
        str(args.sim_python),
        "--inference-python",
        str(args.inference_python),
        "--output-dir",
        str(task_output),
        "--policy-host",
        "127.0.0.1",
        "--policy-port",
        str(pipeline.policy_port),
        "--batches",
        "1",
        "--episodes-per-batch",
        str(args.closed_loop_episodes),
        "--max-attempts-per-episode",
        str(args.max_attempts_per_episode),
        "--environment",
        task.name,
        "--robot",
        args.robot,
        "--prompt",
        "auto",
        "--mujoco-solver",
        MUJOCO_SOLVER,
        "--layout",
        str(args.layout),
        "--style",
        str(args.style),
        "--episode-horizon-sec",
        str(args.episode_horizon_sec),
        "--deploy-gpu",
        str(pipeline.deploy_gpu),
        "--sim-gpu",
        str(pipeline.sim_gpu),
        "--camera-port",
        str(pipeline.camera_port),
        "--action-zmq-port",
        str(pipeline.action_zmq_port),
        "--state-zmq-port",
        str(pipeline.state_zmq_port),
        "--keyboard-port",
        str(pipeline.keyboard_port),
        "--dds-domain-id",
        str(pipeline.dds_domain_id),
        "--lock-file",
        f"/tmp/robocasa-sonic-atomic-eval-pipeline-{pipeline.index}.lock",
    ]
    if args.eight_gpu:
        command.append("--isolated-stack")
    if args.allow_port_migration_on_resume:
        command.append("--allow-port-migration-on-resume")
    return command


def policy_server_environment(
    args: argparse.Namespace,
    pipeline: PipelineSpec,
) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = stack_pythonpath(args)
    environment["CUDA_VISIBLE_DEVICES"] = str(pipeline.policy_gpu)
    environment["CHECKPOINT"] = str(args.checkpoint)
    environment["PORT"] = str(pipeline.policy_port)
    environment["HOST"] = "127.0.0.1"
    environment["DEVICE"] = "cuda:0"
    environment["STRICT"] = "true"
    if args.tensorrt_root.is_dir():
        environment["TensorRT_ROOT"] = str(args.tensorrt_root)
        library_parts = [
            str(args.tensorrt_root / "lib"),
            "/usr/local/cuda/lib64",
            "/opt/onnxruntime/lib",
        ]
        if environment.get("LD_LIBRARY_PATH"):
            library_parts.append(environment["LD_LIBRARY_PATH"])
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(library_parts)
    return environment


def run_pipeline(
    args: argparse.Namespace,
    pipeline: PipelineSpec,
    tasks: list[AtomicTask],
    closed_loop_dir: Path,
) -> dict[str, Any]:
    pipeline_dir = closed_loop_dir / "_pipelines" / f"pipeline_{pipeline.index}"
    summary_path = pipeline_dir / "summary.json"
    task_paths = {
        task.name: closed_loop_dir / "tasks" / task.name / "run_summary.json"
        for task in tasks
    }
    if not args.resume:
        existing = [str(path) for path in task_paths.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "--no-resume requires a fresh --output-dir; existing summaries:\n  "
                + "\n  ".join(existing)
            )
    completed = {
        task.name: read_json(task_paths[task.name])
        for task in tasks
        if args.resume
        and summary_is_complete(
            task_paths[task.name],
            task=task,
            expected_episodes=args.closed_loop_episodes,
        )
    }
    pending = [task for task in tasks if task.name not in completed]
    summary: dict[str, Any] = {
        "complete": not pending,
        "started_at": now_iso(),
        "checkpoint": str(args.checkpoint),
        "pipeline": asdict(pipeline),
        "mujoco_solver": MUJOCO_SOLVER,
        "prompt_mode": "sampled_episode_metadata",
        "tasks": completed,
    }
    atomic_write_json(summary_path, summary)
    if not pending:
        summary["ended_at"] = now_iso()
        atomic_write_json(summary_path, summary)
        return summary

    if not port_is_free(pipeline.policy_port):
        raise RuntimeError(
            f"Policy port {pipeline.policy_port} is already in use. "
            "Refusing to reuse or kill an unidentified server."
        )

    pipeline_dir.mkdir(parents=True, exist_ok=True)
    server_script = (
        args.isaac_repo
        / "examples/GR00TWholeBodyControl/robocasa_sonic/"
        "serve_n17_robocasa_sonic_policy.sh"
    )
    server_log_path = pipeline_dir / "policy_server.log"
    server_log = server_log_path.open("ab", buffering=0)
    server = subprocess.Popen(
        ["bash", str(server_script)],
        cwd=args.isaac_repo,
        env=policy_server_environment(args, pipeline),
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    summary["policy_server_log"] = str(server_log_path)
    atomic_write_json(summary_path, summary)
    try:
        wait_for_policy_server(
            server,
            pipeline.policy_port,
            args.policy_start_timeout,
        )
        for task in pending:
            task_output = closed_loop_dir / "tasks" / task.name
            task_output.mkdir(parents=True, exist_ok=True)
            command = closed_loop_command(args, pipeline, task, task_output)
            log_path = pipeline_dir / f"{task.name}.log"
            print(
                f"[pipeline {pipeline.index}] {task.name} "
                f"policy/deploy/sim={pipeline.policy_gpu}/"
                f"{pipeline.deploy_gpu}/{pipeline.sim_gpu}",
                flush=True,
            )
            with log_path.open("ab", buffering=0) as log_handle:
                result = subprocess.run(
                    command,
                    cwd=args.isaac_repo,
                    env=policy_server_environment(args, pipeline),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            run_summary_path = task_output / "run_summary.json"
            if result.returncode != 0:
                raise RuntimeError(
                    f"Closed-loop task {task.name} exited with code "
                    f"{result.returncode}; see {log_path}"
                )
            if not summary_is_complete(
                run_summary_path,
                task=task,
                expected_episodes=args.closed_loop_episodes,
            ):
                raise RuntimeError(
                    f"Closed-loop task {task.name} exited without a complete "
                    f"{MUJOCO_SOLVER} summary"
                )
            summary["tasks"][task.name] = read_json(run_summary_path)
            atomic_write_json(summary_path, summary)

        summary["complete"] = True
        summary["ended_at"] = now_iso()
        atomic_write_json(summary_path, summary)
        return summary
    except BaseException as error:
        summary["complete"] = False
        summary["ended_at"] = now_iso()
        summary["error"] = repr(error)
        summary["traceback"] = traceback.format_exc()
        atomic_write_json(summary_path, summary)
        raise
    finally:
        stop_process_group(server)
        server_log.close()


def build_pipelines(args: argparse.Namespace) -> list[PipelineSpec]:
    if not args.eight_gpu:
        return [
            PipelineSpec(
                index=0,
                policy_gpu=args.policy_gpu,
                deploy_gpu=args.deploy_gpu,
                sim_gpu=args.sim_gpu,
                policy_port=args.policy_port,
                camera_port=args.camera_port,
                action_zmq_port=args.action_zmq_port,
                state_zmq_port=args.state_zmq_port,
                keyboard_port=args.keyboard_port,
                dds_domain_id=args.dds_domain_id,
            )
        ]

    gpu_pool = args.gpu_pool
    return [
        PipelineSpec(
            index=0,
            policy_gpu=gpu_pool[0],
            deploy_gpu=gpu_pool[1],
            sim_gpu=gpu_pool[2],
            policy_port=args.policy_port,
            camera_port=args.camera_port,
            action_zmq_port=args.action_zmq_port,
            state_zmq_port=args.state_zmq_port,
            keyboard_port=args.keyboard_port,
            dds_domain_id=args.dds_domain_id,
        ),
        PipelineSpec(
            index=1,
            policy_gpu=gpu_pool[3],
            deploy_gpu=gpu_pool[4],
            sim_gpu=gpu_pool[5],
            policy_port=args.policy_port + 10,
            camera_port=args.camera_port + 100,
            action_zmq_port=args.action_zmq_port + 100,
            state_zmq_port=args.state_zmq_port + 100,
            keyboard_port=args.keyboard_port + 100,
            dds_domain_id=args.dds_domain_id + 1,
        ),
    ]


def run_closed_loop(
    args: argparse.Namespace,
    tasks: list[AtomicTask],
) -> dict[str, Any]:
    closed_loop_dir = args.output_dir / "closed_loop"
    pipelines = build_pipelines(args)
    active_pipelines = pipelines[: min(len(pipelines), len(tasks))]
    shards = [tasks[index :: len(active_pipelines)] for index in range(len(active_pipelines))]
    started_at = now_iso()

    if len(active_pipelines) == 1:
        pipeline_summaries = [
            run_pipeline(
                args,
                active_pipelines[0],
                shards[0],
                closed_loop_dir,
            )
        ]
    else:
        with ThreadPoolExecutor(max_workers=len(active_pipelines)) as executor:
            futures = [
                executor.submit(
                    run_pipeline,
                    deepcopy(args),
                    pipeline,
                    shard,
                    closed_loop_dir,
                )
                for pipeline, shard in zip(active_pipelines, shards)
            ]
            pipeline_summaries = [future.result() for future in futures]

    task_summaries: dict[str, Any] = {}
    for pipeline_summary in pipeline_summaries:
        task_summaries.update(pipeline_summary["tasks"])
    missing = [task.name for task in tasks if task.name not in task_summaries]
    if missing:
        raise RuntimeError(
            "Closed-loop pipelines completed without task summaries: "
            + ", ".join(missing)
        )
    accepted_episodes = sum(
        int(task_summary.get("accepted_episodes", 0))
        for task_summary in task_summaries.values()
    )
    successes = sum(
        int(task_summary.get("successes", 0))
        for task_summary in task_summaries.values()
    )
    infra_retries = sum(
        int(task_summary.get("infra_retries", 0))
        for task_summary in task_summaries.values()
    )

    summary = {
        "complete": True,
        "started_at": started_at,
        "ended_at": now_iso(),
        "checkpoint": str(args.checkpoint),
        "selected_tasks": [task.name for task in tasks],
        "mujoco_solver": MUJOCO_SOLVER,
        "prompt_mode": "sampled_episode_metadata",
        "episodes_per_task": args.closed_loop_episodes,
        "accepted_episodes": accepted_episodes,
        "successes": successes,
        "success_rate": successes / accepted_episodes if accepted_episodes else None,
        "infra_retries": infra_retries,
        "pipeline_count": len(active_pipelines),
        "pipelines": pipeline_summaries,
        "tasks": task_summaries,
    }
    atomic_write_json(closed_loop_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_TASKS),
        help=(
            "Atomic task names, comma-separated names, or 'all'. "
            "Defaults to the original OpenDrawer and PickPlaceCounterToStove pair."
        ),
    )
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--isaac-repo", type=Path, default=ISAAC_REPO_DEFAULT)
    parser.add_argument("--gear-repo", type=Path)
    parser.add_argument("--robocasa-repo", type=Path)
    parser.add_argument("--robosuite-repo", type=Path)
    parser.add_argument("--tensorrt-root", type=Path)
    parser.add_argument("--sim-python", type=Path)
    parser.add_argument("--inference-python", type=Path)
    parser.add_argument(
        "--backbone-model-path",
        type=Path,
        help=(
            "Local Cosmos-Reason2-2B directory. When omitted, the evaluator uses "
            "<isaac-repo>/Cosmos-Reason2-2B if present."
        ),
    )
    parser.add_argument("--robot", default="SonicG1")
    parser.add_argument(
        "--layout",
        type=int,
        default=-1,
        help="-1 samples from the layouts supported by each selected task.",
    )
    parser.add_argument(
        "--style",
        type=int,
        default=-1,
        help="-1 samples from the styles supported by each selected task.",
    )
    parser.add_argument("--episode-horizon-sec", type=float, default=40.0)
    parser.add_argument("--closed-loop-episodes", type=int, default=30)
    parser.add_argument("--max-attempts-per-episode", type=int, default=2)
    parser.add_argument("--policy-start-timeout", type=float, default=300.0)
    parser.add_argument("--policy-port", type=int, default=5550)
    parser.add_argument("--camera-port", type=int, default=5555)
    parser.add_argument("--action-zmq-port", type=int, default=5556)
    parser.add_argument("--state-zmq-port", type=int, default=5557)
    parser.add_argument("--keyboard-port", type=int, default=5580)
    parser.add_argument("--dds-domain-id", type=int, default=0)
    parser.add_argument(
        "--allow-port-migration-on-resume",
        action="store_true",
        help=(
            "Allow an interrupted task to resume on different stack transport "
            "ports; the exact migration is recorded in its run_summary.json."
        ),
    )
    parser.add_argument("--policy-gpu", type=int, default=0)
    parser.add_argument("--deploy-gpu", type=int, default=1)
    parser.add_argument("--sim-gpu", type=int, default=2)
    parser.add_argument(
        "--eight-gpu",
        action="store_true",
        help="Use two isolated policy/deploy/sim pipelines on GPUs 0-5.",
    )
    parser.add_argument(
        "--gpu-pool",
        default="0,1,2,3,4,5,6,7",
        help="Eight distinct physical GPU IDs used by --eight-gpu.",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--snapshot-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def resolve_arguments(args: argparse.Namespace) -> argparse.Namespace:
    args.isaac_repo = args.isaac_repo.resolve()
    workspace = args.isaac_repo.parent
    args.gear_repo = (args.gear_repo or workspace / "GR00T-WholeBodyControl").resolve()
    args.robocasa_repo = (args.robocasa_repo or workspace / "robocasa").resolve()
    args.robosuite_repo = (args.robosuite_repo or workspace / "robosuite").resolve()
    args.tensorrt_root = (
        args.tensorrt_root or workspace / "third_party/TensorRT-10.13.3.9"
    ).resolve()
    args.sim_python = Path(
        os.path.abspath(args.sim_python or args.gear_repo / ".venv_sim/bin/python")
    )
    if args.inference_python is not None:
        args.inference_python = Path(os.path.abspath(args.inference_python))
    else:
        inference_candidates = (
            args.gear_repo / ".venv_inference/bin/python",
            args.gear_repo / ".venv_sim/bin/python",
        )
        args.inference_python = next(
            (
                Path(os.path.abspath(candidate))
                for candidate in inference_candidates
                if python_has_inference_runtime(candidate)
            ),
            Path(os.path.abspath(inference_candidates[0])),
        )
    default_backbone = args.isaac_repo / "Cosmos-Reason2-2B"
    if args.backbone_model_path is not None:
        args.backbone_model_path = args.backbone_model_path.resolve()
    elif default_backbone.is_dir():
        args.backbone_model_path = default_backbone.resolve()
    args.gpu_pool = tuple(int(value.strip()) for value in args.gpu_pool.split(","))
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
        if args.output_dir is None:
            run_name = args.checkpoint.parent.name
            args.output_dir = (
                workspace
                / "evals/groot_n17_atomic_closed_loop"
                / run_name
                / args.checkpoint.name
            )
    if args.output_dir is not None:
        args.output_dir = args.output_dir.resolve()
    return args


def validate_arguments(
    args: argparse.Namespace,
    tasks: list[AtomicTask],
) -> None:
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --list-tasks is used")
    complete, missing = checkpoint_files_are_complete(args.checkpoint)
    if not complete:
        raise FileNotFoundError(
            f"Incomplete checkpoint {args.checkpoint}; missing: {', '.join(missing)}"
        )
    for path in (
        args.isaac_repo,
        args.gear_repo,
        args.robocasa_repo,
        args.robosuite_repo,
    ):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (args.sim_python, args.inference_python):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not python_has_inference_runtime(args.inference_python):
        raise RuntimeError(
            "Inference Python is missing numpy, tyro, or pyzmq: "
            f"{args.inference_python}"
        )
    if args.backbone_model_path is not None:
        if not args.snapshot_checkpoint:
            raise ValueError(
                "--backbone-model-path requires checkpoint snapshots; remove "
                "--no-snapshot-checkpoint"
            )
        backbone_config = args.backbone_model_path / "config.json"
        backbone_weights = list(args.backbone_model_path.glob("model*.safetensors"))
        if not backbone_config.is_file() or not backbone_weights:
            raise FileNotFoundError(
                "Incomplete local backbone; expected config.json and "
                f"model*.safetensors in {args.backbone_model_path}"
            )
    if args.output_dir is None:
        raise ValueError("--output-dir could not be resolved")
    if args.robot != "SonicG1":
        raise ValueError(
            "This evaluator requires --robot SonicG1 so PR #212 PickPlace sampling applies"
        )
    if not tasks:
        raise ValueError("No atomic tasks selected")
    if args.closed_loop_episodes <= 0:
        raise ValueError("--closed-loop-episodes must be positive")
    if args.max_attempts_per_episode <= 0:
        raise ValueError("--max-attempts-per-episode must be positive")
    if args.episode_horizon_sec <= 0:
        raise ValueError("--episode-horizon-sec must be positive")
    invalid_layout = [
        task.name
        for task in tasks
        if args.layout >= 0 and args.layout in task.excluded_layouts
    ]
    if invalid_layout:
        raise ValueError(
            f"--layout {args.layout} is excluded by: " + ", ".join(invalid_layout)
        )
    invalid_style = [
        task.name
        for task in tasks
        if args.style >= 0 and args.style in task.excluded_styles
    ]
    if invalid_style:
        raise ValueError(
            f"--style {args.style} is excluded by: " + ", ".join(invalid_style)
        )
    if len({args.policy_gpu, args.deploy_gpu, args.sim_gpu}) != 3:
        raise ValueError("Policy, deploy, and simulation GPUs must be distinct")
    if args.eight_gpu:
        if len(args.gpu_pool) != 8 or len(set(args.gpu_pool)) != 8:
            raise ValueError("--eight-gpu requires exactly eight distinct GPU IDs")
        if any(gpu_id < 0 for gpu_id in args.gpu_pool):
            raise ValueError("--gpu-pool IDs must be non-negative")
    validate_robocasa_pr212(args)


def dry_run_plan(
    args: argparse.Namespace,
    tasks: list[AtomicTask],
    catalog: dict[str, AtomicTask],
) -> dict[str, Any]:
    pipelines = build_pipelines(args)
    active = pipelines[: min(len(pipelines), len(tasks))]
    shards = [tasks[index :: len(active)] for index in range(len(active))]
    return {
        "checkpoint": str(args.checkpoint),
        "backbone_model_path": (
            str(args.backbone_model_path)
            if args.backbone_model_path is not None
            else None
        ),
        "output_dir": str(args.output_dir),
        "protocol": "closed_loop_only",
        "atomic_catalog_size": len(catalog),
        "selected_task_count": len(tasks),
        "selected_tasks": [task.name for task in tasks],
        "mujoco_solver": MUJOCO_SOLVER,
        "prompt_mode": "sampled_episode_metadata",
        "episodes_per_task": args.closed_loop_episodes,
        "pipelines": [
            {
                "resources": asdict(pipeline),
                "tasks": [task.name for task in shard],
                "sample_command": closed_loop_command(
                    args,
                    pipeline,
                    shard[0],
                    args.output_dir / "closed_loop" / "tasks" / shard[0].name,
                ),
            }
            for pipeline, shard in zip(active, shards)
        ],
    }


def main() -> int:
    args = resolve_arguments(build_parser().parse_args())
    for path in (
        args.isaac_repo,
        args.gear_repo,
        args.robocasa_repo,
        args.robosuite_repo,
    ):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not args.sim_python.is_file():
        raise FileNotFoundError(args.sim_python)

    catalog = discover_atomic_tasks(args)
    if args.list_tasks:
        print(
            json.dumps(
                {
                    "count": len(catalog),
                    "tasks": [asdict(task) for task in catalog.values()],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    tasks = resolve_task_selection(args.tasks, catalog)
    validate_arguments(args, tasks)
    if args.dry_run:
        print(
            json.dumps(
                dry_run_plan(args, tasks, catalog),
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / "evaluation.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Evaluation is already running: {lock_path}") from error
        lock.write(f"pid={os.getpid()} started_at={now_iso()}\n")
        lock.flush()

        source_checkpoint = args.checkpoint
        overall_path = args.output_dir / "evaluation_summary.json"
        if overall_path.is_file():
            previous = read_json(overall_path)
            previous_source = previous.get("source_checkpoint")
            if previous_source and Path(previous_source).resolve() != source_checkpoint:
                raise RuntimeError(
                    "Output directory belongs to a different checkpoint: "
                    f"{previous_source} != {source_checkpoint}"
                )
        if args.snapshot_checkpoint:
            args.checkpoint = snapshot_checkpoint(
                source_checkpoint,
                args.output_dir / "checkpoint_snapshot",
            )
            if args.backbone_model_path is not None:
                redirect_snapshot_backbone(
                    args.checkpoint,
                    args.backbone_model_path,
                )

        overall: dict[str, Any] = {
            "complete": False,
            "started_at": now_iso(),
            "protocol": "closed_loop_only",
            "checkpoint": str(args.checkpoint),
            "source_checkpoint": str(source_checkpoint),
            "backbone_model_path": (
                str(args.backbone_model_path)
                if args.backbone_model_path is not None
                else None
            ),
            "atomic_catalog_size": len(catalog),
            "selected_tasks": [task.name for task in tasks],
            "mujoco_solver": MUJOCO_SOLVER,
            "prompt_mode": "sampled_episode_metadata",
            "repositories": {
                "isaac_groot": git_metadata(args.isaac_repo),
                "gear": git_metadata(args.gear_repo),
                "robocasa": git_metadata(args.robocasa_repo),
                "robosuite": git_metadata(args.robosuite_repo),
            },
        }
        atomic_write_json(overall_path, overall)
        try:
            overall["closed_loop"] = run_closed_loop(args, tasks)
            overall["complete"] = True
            overall["ended_at"] = now_iso()
            atomic_write_json(overall_path, overall)
            print(f"Evaluation complete: {overall_path}", flush=True)
            return 0
        except BaseException as error:
            overall["complete"] = False
            overall["ended_at"] = now_iso()
            overall["error"] = repr(error)
            overall["traceback"] = traceback.format_exc()
            atomic_write_json(overall_path, overall)
            raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
