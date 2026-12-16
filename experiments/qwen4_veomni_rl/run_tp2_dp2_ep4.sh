#!/usr/bin/env bash
# Use the matching veRL source and vLLM Ascend package from the recipe lock.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
: "${RUN_DIR:?Set RUN_DIR to a fresh run directory}"
: "${EXPERIMENT_NAME:=qwen4-veomni-pr3-tp2-dp2-ep4}"
export EXPERIMENT_NAME
python3 - <<'PY'
import hashlib
import os
from importlib.util import find_spec
from pathlib import Path

textgr_hashes = {
    "8": "f0e72dee793482057ad6603c54b76669164d0a42bde5d077bc4c939ddf9fced7",
    "16": "b22925640882db6857ea70dfa3751ae1b3dd9acd98cd17352bf3f5f7d3b5d314",
}
rows = os.environ.get("QWEN4_EXPECT_TEXTGR_ROWS", "8")
if rows not in textgr_hashes:
    raise ValueError(f"Unrecognized compiled TextGR row limit: {rows}")
f = Path(find_spec("vllm_ascend").origin).resolve().parent / "models/qwen4_exp/hc_fused.py"
actual = hashlib.sha256(f.read_bytes()).hexdigest()
if actual != textgr_hashes[rows]:
    raise RuntimeError(f"Unexpected source at {f} ({actual})")
print(f"Verified {f} ({actual})")
print(f"Verified compiled TextGR decode row limit = {rows}")
PY

exec bash "$here/run.sh" \
    trainer.val_before_train=True trainer.test_freq=25 "trainer.validation_data_dir=$RUN_DIR/aime2025" \
    +actor_rollout_ref.rollout.allow_full_weight_sleep=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.data_parallel_size=2 \
    actor_rollout_ref.rollout.expert_parallel_size=4 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.80 "$@"
