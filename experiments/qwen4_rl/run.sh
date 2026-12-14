#!/usr/bin/env bash
set -euo pipefail

# Run in the same container and Python environment as the baseline launcher.
overlay=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$overlay:$ASCEND_TOOLKIT_HOME/python/site-packages:$ASCEND_TOOLKIT_HOME/opp/built-in/op_impl/ai_core/tbe${PYTHONPATH:+:$PYTHONPATH}"
export GEN_TP=8 NDEVICES_PER_NODE=16 NNODES=1 FSDP_SIZE=16 EP_SIZE=16 VP_SIZE=16
export MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048
export MODEL_PATH=/inputs/model TRAIN_FILE=/inputs/train.parquet TEST_FILE=/inputs/test.parquet
export TORCH_EXTENSIONS_DIR=/rl-state/torch_extensions RAY_TMPDIR=/rl-state/tmp
export LOG_DIR=/work/logs TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-r3}
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
ulimit -l unlimited
cd /work
python3 -c 'import importlib.util; print("veRL source:", importlib.util.find_spec("verl").origin)'
exec bash /work/src/run_qwen4.sh \
    actor_rollout_ref.actor.fsdp_config.qwen4_ple_sharded_load=True \
    actor_rollout_ref.rollout.max_model_len=3072 \
    data.filter_overlong_prompts_workers=null \
    actor_rollout_ref.actor.use_kl_loss=False \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRACE_WEIGHT_SYNC="1"' \
    "trainer.default_local_dir=/rl-state/checkpoints/$EXPERIMENT_NAME" \
    "hydra.run.dir=/rl-state/hydra/$EXPERIMENT_NAME" \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    +actor_rollout_ref.model.override_config.head_dtype=float32 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32 \
    '+actor_rollout_ref.actor.fsdp_config.router_replay={_target_:verl.workers.config.EngineRouterReplayConfig,mode:R3}' \
    "$@"
