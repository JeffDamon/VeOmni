# Qwen4-35B-A3B GRPO on Ascend A3

## Current launcher

This branch is a candidate for [verl PR #9271](https://github.com/verl-project/verl/pull/9271).
The following revisions passed configuration validation with the VeOmni engine.
A full A3 training run of this combination is pending. The published
[recipe #243](https://github.com/verl-project/verl-ascend-recipe/pull/243) pins
the previous training stack and remains independently reproducible.

| Component | Candidate revision |
| --- | --- |
| VeOmni launcher | [41e8fa8e](https://github.com/JeffDamon/VeOmni/tree/41e8fa8eec27658ca4ec642e6a7c9799dca9eb89/experiments/qwen4_veomni_rl) |
| verl | [743b0029](https://github.com/JeffDamon/verl/tree/743b002990369f2af61347f7e99e9498b6a4acb3) |
| vLLM | [65ada0c4](https://github.com/JeffDamon/vllm/tree/65ada0c40e18d1100deee9c3deb351326a309e82) |
| vLLM-Ascend | [215e9093](https://github.com/JeffDamon/vllm-ascend/tree/215e90939d499cf0c34771e189396d7faaa57059) |

The entry
`run_tp2_dp2_ep4_pr4_rows16.sh` requires verl with `actor.optim.state_offload`
and `rollout.allow_full_weight_sleep`. The latter opts into deep sleep for a
full actor weight refresh. Set it to false if your rollout uses partial
weight updates. The entry keeps AIME validation before training and every
25 steps. Profiling is disabled by default.

In the prepared A3 container, set `MODEL_PATH`, `TRAIN_FILE` and `TEST_FILE` to
the read-only inputs and set `RUN_DIR` to a new writable directory. From the
VeOmni checkout, validate the engine and Hydra configuration before training.

```bash
entry=experiments/qwen4_veomni_rl/run_tp2_dp2_ep4_pr4_rows16.sh
VEOMNI_CHECK_ONLY=1 bash "$entry"
```

Use `bash "$entry"` with a fresh `RUN_DIR` when the devices are available.

The audit checks the native model constructor, R3 configuration, and vLLM
expert output alongside the training metrics. Set `--min-steps` explicitly
for a shorter smoke test.

## Archived v10 reproduction

The checkout helper and the remaining instructions reproduce the original
v10 run using its own launcher. Keep those revisions together. The old verl
commit lacks the options required by the current launcher.

This recipe runs veRL with a native VeOmni actor and vLLM Ascend rollouts.
Use the four source revisions below together. Each public fork also has
the branch `qwen4-ascend`.

| Fork | Pinned source commit | Role |
| --- | --- | --- |
| [VeOmni](https://github.com/JeffDamon/VeOmni/tree/qwen4-ascend) | [`962ae1680a7959ef267c122e1b9567a6e9529e76`](https://github.com/JeffDamon/VeOmni/commit/962ae1680a7959ef267c122e1b9567a6e9529e76) | Native Qwen4 MoE, R3 router replay, FP32 output projection, launch and audit scripts |
| [verl](https://github.com/JeffDamon/verl/tree/qwen4-ascend) | [`d5185ecc9dd7c2c14ed3abcedacefd947dc69a0a`](https://github.com/JeffDamon/verl/commit/d5185ecc9dd7c2c14ed3abcedacefd947dc69a0a) | VeOmni integration, CPU optimizer state offload, routed expert IDs, profiling and full weight refresh |
| [vllm](https://github.com/JeffDamon/vllm/tree/qwen4-ascend) | [`65ada0c40e18d1100deee9c3deb351326a309e82`](https://github.com/JeffDamon/vllm/commit/65ada0c40e18d1100deee9c3deb351326a309e82) | Unmodified `wangx700/vllm` development revision |
| [vllm-ascend](https://github.com/JeffDamon/vllm-ascend/tree/qwen4-ascend) | [`215e90939d499cf0c34771e189396d7faaa57059`](https://github.com/JeffDamon/vllm-ascend/commit/215e90939d499cf0c34771e189396d7faaa57059) | [PR 4](https://github.com/wangx700/vllm-ascend/pull/4) at `8a437ae2` with the compiled TextGR gate mix limit raised to 16 rows |

## Fetch a fixed snapshot

Download [checkout.sh](checkout.sh) from this directory. In Bash, run

```bash
bash checkout.sh qwen4-v10
cd qwen4-v10
export ROOT="$PWD"
recipe="$ROOT/VeOmni/experiments/qwen4_veomni_rl"
```

The script creates a new directory, fetches each full commit ID from its
public fork and verifies the detached HEADs. It refuses existing paths.
The pinned VeOmni commit predates this guide and the checkout helper.
Keep this page open for the remaining instructions.

The two veRL patches mentioned in the original wrapper are already
integrated into the pinned veRL source. The vLLM Ascend checkout includes
the standalone PR 4 PLE history fix and the 16-row change. Do not apply
extra patches or stack PR 3. The row limit applies to eligible compiled
decode tensors with a contiguous last dimension. It is independent of
the prompt and response length limits.

## Prepare the A3 runtime

Use a single Linux aarch64 host with 16 visible logical Ascend devices,
working HCCL, shared memory, a sufficient locked memory limit and
`numactl`. The run used openEuler 24.03 LTS SP4. Selected runtime versions
are listed for comparison.

| Component | Observed version |
| --- | --- |
| Python, CANN, cann_ops_transformer | 3.12.13, 9.3.0.P253, 1.0.0 |
| torch, torch-npu | 2.10.0+cpu, 2.10.0.post7 |
| triton, triton-ascend | 3.6.0, 3.6.0.post2 |
| ray, hydra-core, tensordict, torchdata | 2.48.0, 1.3.8, 0.10.0, 0.11.0 |
| transformers, accelerate, peft | 5.26.0, 1.16.0, 0.22.0 |
| datasets, numpy, pyarrow | 5.2.0, 2.5.5, 26.0.1 |

Start from a compatible A3 image with the toolkit environment loaded.
Install the four checkouts in that environment and build the required
native extensions and Ascend custom operators for the target device.
Use editable installations with the build outputs available to the source
packages. The source pins do not include generated version files,
`_build_info.py`, `_cann_ops_custom`, native libraries or the container.

The run used an untagged vLLM build reporting
`0.1.dev1+g65ada0c40.empty`. Its development version matters for veRL's
profiler and parameter-aware Level 2 sleep logic. This path requires a
full actor weight refresh before inference. Check the loaded sources as
package version strings can reflect an earlier build of the image.

Mount the original Qwen4-35B-A3B checkpoint with its PLE weights and the
tokenizer, DAPO Math 17k training parquet and AIME 2025 test parquet
read-only. Supply trusted inputs because the launcher enables
`trust_remote_code`. This snapshot excludes the experiment weights,
input datasets, run logs and profiler traces.

## Check and run

Run in the same Bash session after building the packages. Adjust the
three input paths and choose a short, fresh local output directory.

```bash
set -euo pipefail
ulimit -l unlimited
export MODEL_PATH=/inputs/model
export TRAIN_FILE=/inputs/train.parquet
export TEST_FILE=/inputs/test.parquet
export RUN_DIR="$ROOT/run-v10"
mkdir -- "$RUN_DIR"
mkdir "$RUN_DIR/aime2025"
export OMP_NUM_THREADS=1 USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1
export TOTAL_TRAINING_STEPS=500 TRAIN_MAX_SAMPLES=10000
export PYTHONPATH="$ROOT/vllm-ascend:$ROOT/VeOmni:$ROOT/verl:$ROOT/vllm${PYTHONPATH:+:$PYTHONPATH}"
entry="$recipe/run_tp2_dp2_ep4_pr4_rows16.sh"

python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os

root = Path(os.environ["ROOT"]).resolve()
for pkg, repo in (("veomni", "VeOmni"), ("verl", "verl"), ("vllm", "vllm"), ("vllm_ascend", "vllm-ascend")):
    path = Path(find_spec(pkg).origin).resolve()
    print(pkg, path)
    if not path.is_relative_to(root / repo):
        raise RuntimeError(f"Unexpected {pkg} installation at {path}")
PY

VEOMNI_CHECK_ONLY=1 bash "$entry" 2>&1 | tee "$RUN_DIR/preflight.log"
```

Check that both backend lines name `VeOmniEngineWithLMHead` and that
the PLE, veRL server and 16-row TextGR source checks pass. The preflight
validates configuration and imports. Start training separately.

```bash
numactl --interleave=all bash "$entry" 2>&1 | tee "$RUN_DIR/console.log"
```

Use the outer wrapper above. It overrides the defaults in `run.sh`.

| Setting | v10 |
| --- | --- |
| Training | VeOmni FSDP2 16, EP 16, PLE 16, Ulysses 1, R3, FP32 logits |
| Rollout | 4 replicas, each TP 2, DP 2, EP 4, PP 1, HCCL AIV, FULL_DECODE_ONLY |
| Batch | 16 prompts × 5 responses, up to 1,024 prompt and 2,048 response tokens, EOS enabled |
| Optimizer | AdamW, constant learning rate 1e-6, CPU optimizer state, KL loss disabled |
| Evaluation | AIME 2025 before training and every 25 steps |
| Profiling | Rollout only, all ranks on steps 5, 10 and 15, 1,024 iterations skipped and 10 recorded per window |
| Persistence | 500 steps requested, periodic checkpointing and resume disabled |

## Audit a completed run

```bash
python3 "$recipe/verify_veomni.py" "$RUN_DIR/console.log" --min-steps 500 > "$RUN_DIR/audit.json"
```

The audit checks backend evidence, consecutive steps, valid response
masks and `training/rollout_logprobs_diff_mean < 0.01` on **every** step.
A partial run or a single violation fails the audit. Use the audit to determine
whether your run met this criterion. Inspect `$RUN_DIR/aime2025`
and `$RUN_DIR/profiles` separately. Compare steady-state timings outside
evaluation and profiling steps. Sampling, input files and the runtime can
affect trajectories and throughput even with identical Git commits.
