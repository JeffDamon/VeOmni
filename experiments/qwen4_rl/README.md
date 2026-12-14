# Qwen4 MoE rollout alignment on Ascend A3

This experiment compares the log probabilities of sampled response tokens
from a veRL FSDP-Turbo actor and two vLLM-Ascend TP8 replicas. The patch
targets veRL. It reuses veRL's VeOmni router replay controller and leaves
the VeOmni training engine unchanged.

The [original experiment](https://github.com/JeffDamon/VeOmni/tree/fbae7cefd26865d523c61249edf574a88d534e18/experiments/qwen4_rl)
contains the patch and launch settings used for the A3 measurements below.
The next revision uses a softmax over the selected logits for normalized
gates. This avoids division by zero if all replayed probabilities underflow.
It also allows an unset `PYTHONPATH`. These changes have CPU coverage only.

## Integration

Use an isolated copy of a veRL checkout with Qwen4 FSDP-Turbo support.
The patch applies to the [Qwen4 integration branch](https://github.com/xssty123/verl/tree/codex/qwen4-rl-a5)
at `f0d06d2d`. That check covers patch compatibility only. The A3 run used
a separately provisioned runtime. This directory does not bundle the
runtime, launcher, weights, data or logs.

From this directory, set `OVERLAY` to the fresh checkout root and run

```bash
git -C "$OVERLAY" apply --check "$PWD/verl.patch"
git -C "$OVERLAY" apply "$PWD/verl.patch"
cp run.sh verify_alignment.py "$OVERLAY/"
```

Run the following inside the training environment with `OVERLAY` set to
the mounted checkout. The example expects CANN, FSDP-Turbo, vLLM-Ascend
with routed expert outputs and a compatible veRL launcher at
`/work/src/run_qwen4.sh`. It expects read-only model and Parquet mounts at
`/inputs/model`, `/inputs/train.parquet` and `/inputs/test.parquet`, plus
writable `/rl-state` and `/work/logs` directories.

```bash
export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
python3 -B "$OVERLAY/verify_alignment.py" -v
numactl --interleave=all bash "$OVERLAY/run.sh" data.train_max_samples=10000
```

## Method

- R3 records expert IDs during generation. The actor replays the IDs per
  token and layer and computes differentiable gate weights from its own
  logits, including during activation recomputation. Packed inputs and
  CP=SP=1 are required. Prefix caching supports the auxiliary expert output.
- Both sides use an FP32 output projection from BF16 parameters. The actor
  uses the standard forward path because the fused path bypasses the head.
  FSDP entropy computation runs without TorchDynamo on Ascend.
- The training configuration used 16 logical NPUs with FSDP, EP and VP
  sizes of 16, 16 prompts per step and five samples per prompt. Length
  limits were 1,024 prompt tokens and 2,048 response tokens. The experiment
  used the unshuffled first 10,000 DAPO records. Filtering retained 9,993.

## Check a training log

```bash
python check_log.py /path/to/console.log --min-steps 7
```

For each step, veRL computes the mean absolute difference between old-actor
and rollout log probabilities over valid response tokens. The checker
requires contiguous steps from 1, valid tokens and a finite value strictly
below 0.01 on **every** step. It also reports the unweighted mean of the
step means. Task accuracy requires a separate evaluation.

## Results for the original experiment

| Window | Mean of step means | Steps below 0.01 |
| --- | ---: | ---: |
| Baseline, first 7 | 0.04593840 | 0 of 7 |
| R3 and FP32, first 7 | 0.00773123 | 7 of 7 |
| R3 and FP32, first 436 | 0.00754779 | 433 of 436 |

The first seven step means decreased by 83.17% on average. The mean step
time changed from 344.84 s to 342.75 s and mean generation time from
76.49 s to 79.49 s. The sampled responses differed across runs.

The longer snapshot **failed** the strict check at steps 157 (0.01002106),
347 (0.01098143) and 348 (0.01098461). Its last 88 steps were below 0.01.
The snapshot covers part of a 500-step run. The data do not establish a
cause for the three excursions.
