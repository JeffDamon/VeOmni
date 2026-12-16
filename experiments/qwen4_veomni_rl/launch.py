"""Run veRL GRPO only with the native VeOmni actor and reference backends."""

import os

import hydra
from omegaconf import OmegaConf
from verl.trainer import main_ppo
from verl.workers.config.rollout import RolloutConfig
from verl.workers.engine import EngineRegistry


def check_backend(config):
    if config.model_engine != "veomni" or os.environ.get("MODELING_BACKEND", "veomni") != "veomni":
        raise ValueError("Qwen4 GRPO requires the native VeOmni model and engine")
    rollout = config.actor_rollout_ref.rollout
    if config.actor_rollout_ref.actor.veomni.router_replay.mode != "R3" or not rollout.enable_rollout_routing_replay:
        raise ValueError("Enable R3 on the VeOmni actor and return routed expert IDs from vLLM")
    if rollout.get("allow_full_weight_sleep") and "allow_full_weight_sleep" not in RolloutConfig.__dataclass_fields__:
        raise RuntimeError("The installed veRL lacks the full-weight sleep option. Use the matching recipe revision.")
    for role in ("actor", "ref"):
        worker = config.actor_rollout_ref[role]
        if worker.strategy != "veomni" or worker.veomni.strategy != "veomni" or worker.veomni.force_use_huggingface:
            raise ValueError(f"{role} must use VeOmni with a native model")
        engine = EngineRegistry.get_engine_cls("language_model", worker.strategy)
        if (
            engine.__module__ != "verl.workers.engine.veomni.transformer_impl"
            or engine.__name__ != "VeOmniEngineWithLMHead"
        ):
            raise RuntimeError(f"Unexpected {role} engine {engine}")
        print(f"Backend check {role}={engine.__module__}.{engine.__name__}", flush=True)


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def launch(config):
    check_backend(config)
    if os.environ.get("VEOMNI_CHECK_ONLY") == "1":
        main_ppo.validate_config(
            config=config,
            use_reference_policy=main_ppo.need_reference_policy(config),
            use_critic=main_ppo.need_critic(config),
        )
        print(OmegaConf.to_yaml(config))
        return
    main_ppo.main(config)


if __name__ == "__main__":
    launch()
