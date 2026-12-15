#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL_PATH:=/inputs/model}" "${TRAIN_FILE:=/inputs/train.parquet}" "${TEST_FILE:=/inputs/test.parquet}"
: "${RUN_DIR:?Set RUN_DIR to a fresh directory for this run}"
: "${TOTAL_TRAINING_STEPS:=500}" "${TRAIN_MAX_SAMPLES:=10000}"
: "${EXPERIMENT_NAME:=qwen4-veomni-grpo}"
for input in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
    test -r "$input" || { echo "Missing $input" >&2; exit 1; }
done

export MODELING_BACKEND=veomni USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RUN_DIR/torch_extensions}"
export RAY_TMPDIR="${RAY_TMPDIR:-$RUN_DIR/ray}"
mkdir -p "$RUN_DIR" "$TORCH_EXTENSIONS_DIR" "$RAY_TMPDIR"
hf_modules_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
export PYTHONPATH="$hf_modules_cache${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_CONNECT_TIMEOUT=1500 HCCL_HOST_SOCKET_PORT_RANGE=60000-60050 HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 CPU_AFFINITY_CONF=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1 TASK_QUEUE_ENABLE=2 MULTI_STREAM_MEMORY_REUSE=1 HCCL_OP_EXPANSION_MODE=AIV

engine=()
for role in actor ref; do
    p="actor_rollout_ref.$role.veomni"
    engine+=(
        "$p.fsdp_size=16" "$p.expert_parallel_size=16" "$p.ple_parallel_size=16"
        "$p.ulysses_parallel_size=1" "$p.param_offload=True" "$p.enable_fsdp_offload=False"
        "$p.attn_implementation=sdpa" "$p.moe_implementation=fused_npu"
        "$p.use_torch_compile=False" "$p.entropy_from_logits_with_chunking=True"
    )
done

exec python3 "$here/launch.py" \
    model_engine=veomni algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    "data.train_files=$TRAIN_FILE" "data.val_files=$TEST_FILE" "data.train_max_samples=$TRAIN_MAX_SAMPLES" \
    data.train_batch_size=16 data.max_prompt_length=1024 data.max_response_length=2048 \
    data.filter_overlong_prompts=True data.filter_overlong_prompts_workers=null \
    data.truncation=error data.image_key=images data.shuffle=False \
    "actor_rollout_ref.model.path=$MODEL_PATH" actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    +actor_rollout_ref.model.override_config.head_dtype=float32 \
    "${engine[@]}" actor_rollout_ref.actor.veomni.optimizer_offload=False \
    actor_rollout_ref.actor.veomni.entropy_checkpointing=True actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.veomni.router_replay.mode=R3 \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer=adamw \
    +actor_rollout_ref.actor.optim.override_optimizer_config.state_offload=cpu \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.ignore_eos=False actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 actor_rollout_ref.rollout.max_model_len=3072 \
    actor_rollout_ref.rollout.free_cache_engine=True actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.enable_prefix_caching=True actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]' \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32 \
    trainer.device=npu trainer.critic_warmup=0 "trainer.logger=['console']" \
    trainer.project_name=GRPO-Qwen4 "trainer.experiment_name=$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node=16 trainer.nnodes=1 trainer.balance_batch=False trainer.resume_mode=disable \
    trainer.val_before_train=False trainer.save_freq=-1 trainer.test_freq=-1 \
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS" "trainer.default_local_dir=$RUN_DIR/checkpoints" \
    "hydra.run.dir=$RUN_DIR/hydra" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR" \
    '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.MODELING_BACKEND="veomni"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRACE_WEIGHT_SYNC="1"' "$@"
