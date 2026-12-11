# GR00T N1.7 on RoboCasa-G1

This fork of [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) (N1.7) trains and evaluates
GR00T N1.7 on [RoboCasa-G1](https://github.com/robocasa/robocasa-g1): kitchen tasks for the
Unitree G1 humanoid driven by the SONIC whole-body controller. The policy outputs SONIC's
64-value motion token plus two 7-joint Dex3 hand targets (embodiment `UNITREE_G1_SONIC`).
For GR00T itself (model, installation on other platforms, other embodiments) see the
upstream repository.

Everything for RoboCasa-G1 lives in `examples/GR00TWholeBodyControl/robocasa_sonic/`:

| File | Purpose |
| --- | --- |
| `train_n17_robocasa_sonic.sh` | finetune N1.7 on one or several RoboCasa-G1 datasets |
| `sync_eval.py` | benchmark eval with the simulator paused during inference |
| `run_eval.py`, `sim_episode.py` | benchmark eval with the real SONIC controller in real time (async inference) |
| `serve_n17_robocasa_sonic_policy.sh` | serve a checkpoint with the GR00T PolicyServer |
| `check_env.sh` | import check for the training and eval environments |

## Results

Checkpoint `g1_n17_multitask_40k_b256` (step 40,000), trained on all 40 RoboCasa-G1 training
tasks; RoboCasa-G1 benchmark, 50 tasks x 30 episodes:

| Split | Sync eval (MuJoCo 3.3.1) |
| --- | ---: |
| Atomic-Seen (25 tasks) | 278/750 (37.1%) |
| Composite-Seen (15 tasks) | 139/450 (30.9%) |
| Composite-Unseen (10 tasks) | 49/300 (16.3%) |
| **Overall** | **466/1500 (31.1%)** |

Composite-Unseen is carried by RotatePan (27/30; its success check accepts any 15° turn of
the pan, close to the seen TiltPan) and OrganizeVegetables (11/30); the other eight unseen
tasks score 11/240. The async eval of the same checkpoint is in progress.

## Setup

1. **This repository.** `uv sync` builds `.venv` (Python 3.10, PyTorch 2.7). Run
   `git lfs pull --include="scripts/deployment/dgpu/wheels/*"` first: `uv sync` reads every
   wheel in the lock, including the aarch64 ones stored in Git LFS. The N1.7 backbone
   `nvidia/Cosmos-Reason2-2B` is gated: accept its license on Hugging Face with the account
   whose token you use, or provide a local cache.
2. **RoboCasa-G1 simulator.** Follow the RoboCasa-G1 installation guide
   (`docs/g1/installation.md`): robocasa-g1, robosuite (SONIC branch), robosuite_models,
   kitchen assets, and a simulator environment. Make one environment per MuJoCo version
   used below (3.3.1 for sync eval, 3.9.0 for async eval).
3. **SONIC (async eval only).** [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)
   at `a9d20b2`. Run `git lfs pull --include="gear_sonic/**,gear_sonic_deploy/**"` (meshes,
   reference motions and libraries are LFS files), place the release ONNX models
   (`policy/release/model_decoder.onnx`, `model_encoder.onnx`,
   `planner/target_vel/V2/planner_sonic.onnx`), and build `gear_sonic_deploy` against
   TensorRT 10.13 (`cmake -S . -B build && cmake --build build`). The deploy needs
   `libyaml-cpp-dev libeigen3-dev libmsgpack-dev libzmq3-dev nlohmann-json3-dev libgtest-dev`.
   The policy-side client `run_vla_inference.py` runs in this repository's environment with
   `uv pip install pin pyzmq msgpack msgpack-numpy tyro opencv-python`.

`check_env.sh` checks the imports of all three.

## Data

The released dataset is [robocasa/robocasa-g1](https://huggingface.co/datasets/robocasa/robocasa-g1)
(LeRobot v2.1): 40 task folders under `lerobot/Atomic Tasks/` and `lerobot/Composite Tasks/`,
50 demonstrations each, three 640x480 cameras. The ten Composite-Unseen tasks have no data.
Training computes `meta/stats.json` on first use.

## Train

```bash
D=/path/to/robocasa-g1/lerobot
DATASET_PATH=$(ls -d "$D/Atomic Tasks"/robocasa_* "$D/Composite Tasks"/robocasa_* | paste -sd:) \
NUM_GPUS=8 GLOBAL_BATCH_SIZE=256 MAX_STEPS=40000 SAVE_STEPS=5000 \
EXPERIMENT_NAME=g1_n17_multitask_40k_b256 \
bash examples/GR00TWholeBodyControl/robocasa_sonic/train_n17_robocasa_sonic.sh
```

The wrapper runs `examples/finetune.sh` from `nvidia/GR00T-N1.7-3B` with embodiment
`UNITREE_G1_SONIC`, percentile normalization, learning rate 1e-4 and the `ego_view` camera
only. `DATASET_PATH` lists the task folders separated by `:` (they contain spaces; keep the
quotes). Fewer GPUs at the same global batch: `GLOBAL_BATCH_SIZE` is counted before gradient
accumulation, so 4 GPUs with `GLOBAL_BATCH_SIZE=128` and `-- --gradient_accumulation_steps 2`
also give 256. That run took 5.8 h on 4x H100 (1.9 steps/s, final loss 0.031; 24 GB per GPU).
For cluster jobs without network access set `HF_HUB_OFFLINE=1` and `GROOT_PATCH_MISTRAL=1`
(transformers otherwise queries the Hub while loading the tokenizer).

## Evaluate

Two modes score a checkpoint on the 50 RoboCasa-G1 tasks x 30 episodes, with the benchmark
seeds and episode limits counted in 200 Hz simulation steps (40 s Atomic, 180 s Composite).
Both write one JSON per episode to `<out-dir>/results` (a run resumes by skipping them), and
`run_eval.py summarize --out-dir <out-dir>` reports either.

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
HF_HUB_OFFLINE=1 python examples/GR00TWholeBodyControl/robocasa_sonic/sync_eval.py run \
  --checkpoint /path/to/checkpoint --out-dir $W/eval/<run> --gpus 0,1,2,3,4,5,6,7 --workers-per-gpu 3 \
  --decoder $W/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_decoder.onnx
```

Run it with this repository's environment plus the simulator packages: `mujoco==3.3.1`,
`onnxruntime`, and robosuite, robosuite_models and robocasa-g1 installed `--no-deps`, with
GR00T-WholeBodyControl on the path (`sim_episode.py` imports its helpers). Each worker loads
the policy on its GPU. Per policy query it executes 20 rows of the 40-row chunk; each row is
decoded into body targets held for four physics steps, with the Dex3 hand clamp at every
physics step.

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

Each GPU slot runs one stack in its own network namespace (`unshare -rn`), because the C++
deploy always uses DDS domain 0 and fixed ZMQ ports. A stack keeps one PolicyServer warm and,
per episode, starts `sim_episode.py`, the C++ deploy (`zmq_manager` input) and
`run_vla_inference.py`, then stops their process groups. `sim_episode.py` builds the seeded
kitchen as the benchmark protocol specifies and starts SONIC with its `k -> i -> p` sequence
while the elastic band holds the robot, each key acknowledged through the deploy's
`g1_debug` state; the band is released at the first policy token. Shutdown never sends `p`
or `k` (both toggle).

**Real time is asserted.** An episode whose real-time factor drops below 0.90 in any 1 s
window or below 0.97 overall raises `RtfViolation` and is never scored as a success; it is
retried once with the same seed, then recorded as `rtf_violation` (a failure, listed in the
summary). Three violations in a row on one stack stop the run (`<out-dir>/STOP`), since that
points at the machine; delete the file to resume.

Physics sets the budget: a kitchen step takes 1-2.5 ms on a 5.7 GHz desktop core with MuJoCo
3.9.0 (up to 4.6 ms in the heaviest scenes, which then miss real time), and 3.5-5 ms on Xeon
8480C or Gold 5320 cores, which is too slow. Rendering the 640x480 ego camera costs 0.5-1 ms
per frame on the GPU. Pin each simulator to its own performance core with `--sim-cpus`
(the stack's other processes are kept off those cores), run only as many stacks as the GPU
holds (each keeps a PolicyServer and TensorRT engines; three fit in 32 GB), and keep other
work off the machine. Check the per-second `[rtf]` lines in
`episodes/*/*/attempt_*/sim.log` on a new machine first.

## Serve A Checkpoint

```bash
CHECKPOINT=/path/to/checkpoint PORT=5550 \
bash examples/GR00TWholeBodyControl/robocasa_sonic/serve_n17_robocasa_sonic_policy.sh
```

## Known Issues

- The SONIC deploy must not be started through `gear_sonic_deploy/scripts/setup_env.sh` on
  machines with ROS: it puts ROS's Cyclone DDS (`libddsc`) on `LD_LIBRARY_PATH`, which mixes
  with SONIC's bundled `libddscxx` and corrupts the heap (`free(): invalid next size`).
  `run_eval.py` launches the binary directly with the bundled DDS libraries first.
- gear_sonic's `UnitreeSdk2Bridge` starts its command subscribers before creating their
  locks, so a command that arrives during construction kills the subscriber thread.
  `sim_episode.py` creates the bridge before the deploy starts.
- A GPU that faults deterministically in training shows up on one rank (an illegal memory
  access in DeepSpeed's Adam step). Remapping `CUDA_VISIBLE_DEVICES` tells a bad GPU (the
  error follows the GPU) from a software fault (it follows the rank).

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
