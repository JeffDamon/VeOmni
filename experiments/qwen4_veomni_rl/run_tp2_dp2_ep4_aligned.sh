#!/usr/bin/env bash
# Keep the base A3 recipe available for comparisons with identical rollout traffic.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0 VLLM_ASCEND_ENABLE_NZ=0
# veRL sets TASK_QUEUE_ENABLE=1 on rollout workers via VLLM_ASCEND_TASK_QUEUE_ENABLE.
# The base launcher keeps the actor queue at 2 and sets weight_nz_mode=0.
args=()
for key in HCCL_OP_EXPANSION_MODE HCCL_BUFFSIZE PYTORCH_NPU_ALLOC_CONF \
           VLLM_ENGINE_READY_TIMEOUT_S VLLM_ASCEND_ENABLE_FLASHCOMM1 VLLM_ASCEND_ENABLE_NZ; do
    args+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key=\"${!key}\"")
    printf '%s=%s\n' "$key" "${!key}"
done
exec bash "$here/run_tp2_dp2_ep4.sh" "${args[@]}" "$@"
