# RoboCasa SONIC N1.7 Workflow

This directory contains the reproducible commands used for the RoboCasa SONIC
N1.7 train/eval loop. The intended cluster checkout is:

```bash
/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa/Isaac-GR00T-official
```

Do not write new persistent artifacts under `/mnt/amlfs-07` for this workflow.
Use `/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa` for code, datasets,
checkpoints, logs, and eval outputs.

## Install SONIC Deploy On L40

The upstream SONIC deployment docs require TensorRT 10.13 on x86_64. Do not
use the system TensorRT 10.9 packages, and do not reuse `.trt` engines made
with another TensorRT version or GPU model.

```bash
ROOT=/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa
GEAR_REPO="$ROOT/GR00T-WholeBodyControl-clean-trt1013"
export TensorRT_ROOT="$ROOT/third_party/TensorRT-10.13.3.9"
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:/usr/local/cuda/lib64:/opt/onnxruntime/lib"

cd "$GEAR_REPO"
"$ROOT/GR00T-WholeBodyControl/.venv_sim/bin/python" download_from_hf.py

cd gear_sonic_deploy
./scripts/install_deps.sh
source scripts/setup_env.sh
just build
```

Before the first run, `find "$GEAR_REPO/gear_sonic_deploy" -name '*.trt'`
must print nothing. The first run generates L40 engines. Verify the build:

```bash
grep -E '^TensorRT_(INCLUDE_DIR|nvinfer_LIBRARY|nvonnxparser_LIBRARY)' build/CMakeCache.txt
LD_LIBRARY_PATH="$TensorRT_ROOT/lib:$LD_LIBRARY_PATH" \
  ldd target/release/g1_deploy_onnx_ref | grep -E 'nvinfer|nvonnxparser'
git -C "$GEAR_REPO" status --short --untracked-files=all
```

The CMake and `ldd` paths must resolve under `TensorRT-10.13.3.9`, and the
Git status must be empty. ONNX and generated TRT files are intentionally
ignored by the upstream repository.


## Environment Check

```bash
ROOT=/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa
cd "$ROOT/Isaac-GR00T-official"
GEAR_REPO="$ROOT/GR00T-WholeBodyControl-clean-trt1013" \
  bash examples/GR00TWholeBodyControl/robocasa_sonic/check_env.sh
```

This verifies the `UNITREE_G1_SONIC` embodiment and the local GR00T env. If
`GEAR_REPO`, `ROBOCASA_REPO`, or `ROBOSUITE_REPO` are not siblings of the
checkout, pass them as environment variables.

## Train

```bash
cd /mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa/Isaac-GR00T-official
DATASET_PATH=/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa/datasets/robocasa_kitchen_layout1_vr_try3_2026-06-26-17-27-10 \
NUM_GPUS=8 \
bash examples/GR00TWholeBodyControl/robocasa_sonic/train_n17_robocasa_sonic.sh
```

The wrapper uses the official `examples/finetune.sh`, base checkpoint
`nvidia/GR00T-N1.7-3B`, and embodiment tag `UNITREE_G1_SONIC`.

## Serve A Checkpoint

```bash
cd /mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa/Isaac-GR00T-official
CHECKPOINT=/path/to/checkpoint \
PORT=5550 \
bash examples/GR00TWholeBodyControl/robocasa_sonic/serve_n17_robocasa_sonic_policy.sh
```

## Run Local SONIC Eval Stack

Start the policy server first, then run:

```bash
ROOT=/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa
GEAR_REPO="$ROOT/GR00T-WholeBodyControl-clean-trt1013"
export TensorRT_ROOT="$ROOT/third_party/TensorRT-10.13.3.9"
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:/usr/local/cuda/lib64:/opt/onnxruntime/lib"
export PYTHONPATH="$GEAR_REPO:$ROOT/Isaac-GR00T-official:$ROOT/robocasa-dev-sonic-vla"
cd "$ROOT/Isaac-GR00T-official"

"$ROOT/GR00T-WholeBodyControl/.venv_sim/bin/python" \
  -m examples.GR00TWholeBodyControl.robocasa_sonic.run_vla_eval \
  --gear-repo "$GEAR_REPO" \
  --sim-python "$ROOT/GR00T-WholeBodyControl/.venv_sim/bin/python" \
  --inference-python "$ROOT/GR00T-WholeBodyControl/.venv_inference/bin/python" \
  --policy-host localhost \
  --policy-port 5550 \
  --episodes-per-batch 30
```

For each requested episode, the orchestrator starts a fresh:

- C++ SONIC deploy using `zmq_manager` in simulation mode
- VLA inference: `gear_sonic/scripts/run_vla_inference.py`
- RoboCasa MuJoCo worker: `episode.py`

The policy server stays warm. `run_vla_eval.py` owns process cleanup, atomic
summaries, resumable batches, H.264 videos, and infrastructure classification.
Automatic retries default to one attempt; set `--max-attempts-per-episode`
explicitly to opt in. No motion-token clamping is enabled. Output goes under
`/mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa/sonic_n17_eval`.

## Evaluate RoboCasa Atomic Tasks

`eval_n17_atomic_tasks.sh` runs closed-loop evaluation for any task in
RoboCasa's canonical `ATOMIC_TASK_DATASETS` registry. The original OpenDrawer
and PickPlaceCounterToStove pair is the backward-compatible default; it is no
longer handled by separate task-specific arguments.

Every episode is created with `SonicG1` and MuJoCo `PGS`, matching RoboCasa
PR #212. After reset, the simulator writes the exact sampled episode language
instruction before the VLA process starts. This is important for PickPlace
tasks because the prompt names the object that was actually sampled. For
PickPlaceCounterToStove, PR #212 also constrains the generated plate to the
front half of the counter for SonicG1.

On the `10.0.8.184` workspace, run:

```bash
ROOT=/mnt/raid0/workspace/licy
CHECKPOINT="$ROOT/sonic_n17_runs/<run>/checkpoint-5000"
OUTPUT="$ROOT/evals/groot_n17_atomic_closed_loop/<run>/checkpoint-5000"

cd "$ROOT/Isaac-GR00T"
bash examples/GR00TWholeBodyControl/robocasa_sonic/eval_n17_atomic_tasks.sh \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT" \
  --tasks OpenDrawer PickPlaceCounterToStove \
  --closed-loop-episodes 30 \
  --max-attempts-per-episode 2
```

Use `--tasks all` for all atomic tasks, or pass any subset as whitespace- or
comma-separated names. `--list-tasks` prints the catalog from the checked-out
RoboCasa version. `--eight-gpu` shards the selected tasks over two isolated
policy/deploy/simulator pipelines on GPUs 0-5. Layout and style default to `-1`,
so each task samples only from its supported kitchen layouts and styles; an
explicit excluded layout or style is rejected before evaluation starts.

The combined machine-readable report is `evaluation_summary.json`; detailed
per-task reports are under `closed_loop/tasks/<Task>/run_summary.json`. At
startup the evaluator hard-links the model and processor files into
`checkpoint_snapshot/`, so training checkpoint retention cannot remove the
checkpoint while a long closed-loop run is still using it. The legacy
`eval_n17_cleaned_two_tasks.sh` entrypoint delegates to the atomic evaluator.

### Startup protocol

`protocol.py` follows SONIC's documented `k -> i -> p` sequence without using
base height as a readiness proxy:

1. Construct the simulator DDS bridge before starting C++, then block without
   publishing LowState or advancing MuJoCo.
2. Start C++ and wait for `G1Deploy object created successfully!`.
3. Release the worker to begin DDS exchange and apply C++'s default-standing
   commands for 3.5 seconds.
4. Send `k`; require a new C++ control index and a later body lowcmd.
5. Repeat `i` until C++ echoes the checkpoint-specific initial token. Require
   the next C++ control index, clear the DDS latch, and hold fresh body lowcmds
   for one second.
6. Send `p`, require a non-standing policy token plus sustained body lowcmds,
   then release the elastic band and start the episode loop.

Shutdown terminates the owned process groups directly. It deliberately does not
send `p` or `k`, because both SONIC keyboard commands are non-idempotent toggles.

## Debug Pointers For The Falling Issue

- Eval lifecycle and acceptance: `run_vla_eval.py`
- SONIC startup acknowledgments: `protocol.py`
- RoboCasa worker and DDS bridge stepping: `episode.py`
- Latent VLA runner initial token, policy loop, and token publish:
  `../GR00T-WholeBodyControl/gear_sonic/scripts/run_vla_inference.py`
- Elastic band controller:
  `../robosuite/robosuite/controllers/composite/sonic_whole_body_controller.py`
- DDS action source and first-lowcmd behavior:
  `../robosuite/robosuite/utils/sonic/action_sources.py`
- C++ ZMQ manager FSM:
  `../GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/zmq_manager.hpp`
- C++ deploy main loop:
  `../GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp`
- SONIC action modality config:
  `gr00t/configs/data/embodiment_configs.py`
- Policy server:
  `gr00t/eval/run_gr00t_server.py`
