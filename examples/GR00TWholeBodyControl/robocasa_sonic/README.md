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
For multitask training, set `DATASET_PATH` to several datasets separated by `:`.

## Serve A Checkpoint

```bash
cd /mnt/amlfs-01/shared/robocasa_benchmark/new-robocasa/Isaac-GR00T-official
CHECKPOINT=/path/to/checkpoint \
PORT=5550 \
bash examples/GR00TWholeBodyControl/robocasa_sonic/serve_n17_robocasa_sonic_policy.sh
```

## Evaluate On The RoboCasa-G1 Benchmark

Two evaluation modes score a checkpoint on the 50 RoboCasa-G1 tasks x 30 episodes, with the
benchmark seeds and episode limits counted in 200 Hz simulation steps (40 s Atomic, 180 s
Composite). Both write one JSON per episode to `<out-dir>/results` (a run resumes by skipping
them), and `run_eval.py summarize --out-dir <out-dir>` reports either.

| | Sync: `sync_eval.py` | Async: `run_eval.py` |
| --- | --- | --- |
| Simulator during inference | paused | keeps running in real time |
| SONIC controller | decoder in Python (ONNX Runtime), stepped with the simulation | the C++ deploy, as on the robot |
| Policy client | `Gr00tPolicy` in the worker process | `run_vla_inference.py` (latency-compensated) |
| MuJoCo | 3.3.1, the version that recorded the released data | 3.9.0 (3.3.1 is too slow for real time) |
| Hardware | any; one worker per ~6 GB of GPU memory | a fast single core per stack (desktop-class CPU) |
| 1,500 episodes | ~4.5 h on 8x RTX A5000 (24 workers) | ~15 h with 3 stacks on one RTX 5090 |

Sync follows the benchmark protocol and is the reproducible score. Async measures what the
robot sees: inference latency, the real controller, and the state `run_vla_inference.py`
builds (it copies the left hand's middle-finger reading to the index finger, a hardware
coupling the released data does not have). Report which mode a number comes from.

### Sync

```bash
W=/path/to/workspace   # robocasa-g1, GR00T-WholeBodyControl, this repo
python examples/GR00TWholeBodyControl/robocasa_sonic/sync_eval.py run \
  --checkpoint /path/to/checkpoint --out-dir $W/eval/<run> --gpus 0,1,2,3,4,5,6,7 --workers-per-gpu 3 \
  --decoder $W/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_decoder.onnx
```

Run it with this repo's environment plus the simulator packages: `mujoco==3.3.1`,
`onnxruntime`, and robosuite (SONIC branch), robosuite_models and robocasa-g1 installed
`--no-deps`, with GR00T-WholeBodyControl on the path (`sim_episode.py` imports its helpers).
Each worker loads the policy on its GPU. Per policy query it executes 20 rows of the 40-row
chunk; each row is decoded into body targets held for four physics steps, with the Dex3 hand
clamp at every physics step. Set `HF_HUB_OFFLINE=1` with a local cache that holds
`nvidia/Cosmos-Reason2-2B`.

### Async

```bash
W=/path/to/workspace   # robocasa-g1, GR00T-WholeBodyControl (built deploy), this repo, envs
export TensorRT_ROOT=$W/third_party/TensorRT
export LD_LIBRARY_PATH=$TensorRT_ROOT/lib:$W/third_party/onnxruntime/lib:/usr/local/cuda/lib64
python examples/GR00TWholeBodyControl/robocasa_sonic/run_eval.py run \
  --checkpoint /path/to/checkpoint --out-dir $W/eval/<run> --gpus 0,0,0 --sim-cpus 0,2,4 \
  --gear-repo $W/GR00T-WholeBodyControl --sim-python $W/envs/sim39/bin/python \
  --groot-python $PWD/.venv/bin/python
```

Each GPU runs one stack in its own network namespace (`unshare -rn`), because the C++
deploy always uses DDS domain 0 and fixed ZMQ ports. A stack keeps one PolicyServer warm
and, per episode, starts `sim_episode.py`, the C++ deploy (`zmq_manager` input) and
`run_vla_inference.py`, then stops their process groups. `--groot-python` needs this
repo's environment plus `pin pyzmq msgpack msgpack-numpy tyro opencv-python`.

`sim_episode.py` builds the seeded kitchen as the benchmark protocol specifies and starts
SONIC with its `k -> i -> p` sequence while the elastic band holds the robot, each key
acknowledged through C++'s `g1_debug` state; the band is released at the first policy
token. Shutdown never sends `p` or `k` (both toggle).

**Real time is asserted.** An episode whose real-time factor drops below 0.90 in any
1 s window or below 0.97 overall raises `RtfViolation` and is never scored as a success; it
is retried once with the same seed, then recorded as `rtf_violation` (a failure, listed in
the summary). Some kitchens are too heavy for real time on any CPU (CheesyBread episode 0
steps in 4.6 ms); three violations in a row on one stack stop the run (`<out-dir>/STOP`),
since that points at the machine. Use
MuJoCo 3.9.0 (`sim39`): on 3.3.1, the version that recorded the released data, a kitchen
step alone takes 3.5-4 ms of the 5 ms budget even on a fast desktop CPU. Physics dominates
the step, so real time needs a fast single core: a 5.7 GHz desktop core runs a kitchen step
in about 2.4 ms, a Xeon 8480C or Gold 5320 core in 4-5 ms, which is too slow. Pin each
simulator to its own performance core with `--sim-cpus`, and run only as many stacks as
the GPU holds (each keeps a PolicyServer and TensorRT engines; three fit in 32 GB). Check
the per-second `[rtf]` lines in `episodes/*/*/attempt_*/sim.log` on a new machine first.

Results: one JSON per episode in `<out-dir>/results` (the run resumes by skipping them),
per-attempt logs under `<out-dir>/episodes`, and `summary.txt` with success rates per
task and per split, outcome counts and RTF.

## Debug Pointers

- Sync eval, Python SONIC decoder and hand clamp: `sync_eval.py`
- Async episode, startup sequence, RTF assert: `sim_episode.py`
- Async stacks, process lifecycle, retries; summary for both modes: `run_eval.py`
- Latent VLA runner (initial token, async policy loop, latency compensation):
  `GR00T-WholeBodyControl/gear_sonic/scripts/run_vla_inference.py`
- DDS bridge and elastic band: robosuite `robosuite/utils/sonic/bridge.py`,
  `robosuite/controllers/composite/sonic_whole_body_controller.py`
- C++ ZMQ manager FSM:
  `GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/zmq_manager.hpp`
- SONIC action modality config: `gr00t/configs/data/embodiment_configs.py`
- Policy server: `gr00t/eval/run_gr00t_server.py`
