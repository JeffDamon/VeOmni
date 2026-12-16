"""Verify engine identity before accepting any Qwen4 GRPO metrics."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


METRIC = "training/rollout_logprobs_diff_mean"


def audit(path, expected):
    engine = "verl.workers.engine.veomni.transformer_impl.VeOmniEngineWithLMHead"
    model = "veomni.models.transformers.qwen4_exp.modeling_qwen4_exp.Qwen4MoeForConditionalGeneration"
    marks = {
        "actor": "Backend check actor=" + engine,
        "ref_config": "Backend check ref=" + engine,
        "worker": "Built foundation model class: " + model,
        "r3": "'mode': 'R3'",
        "routed_experts": "--enable_return_routed_experts",
        "trainer": "Total training steps: ",
    }
    evidence = {}
    steps = []
    planned = None
    with path.open(encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            for key, text in marks.items():
                if text in line:
                    evidence.setdefault(key, i)
            if marks["trainer"] in line:
                planned = int(line.split(marks["trainer"], 1)[1].split()[0])
            if "'strategy': 'fsdp_turbo'" in line or "FSDPTurboEngineWithLMHead" in line:
                raise ValueError(f"Turbo backend found on line {i}")
            if "training/global_step:" not in line:
                continue
            if set(marks) != set(evidence):
                raise ValueError(f"Native VeOmni evidence missing before metrics on line {i}")
            fields = dict(re.findall(r"(?:^| - )([\w/]+):([^\s]+)", line))
            n = int(fields["training/global_step"])
            if n != len(steps) + 1 or n > planned or float(fields["training/rollout_probs_diff_valid"]) != 1:
                raise ValueError(f"Unexpected step or invalid response mask at step {n}")
            step = {"step": n, "line": i}
            for key in (METRIC, "actor/grad_norm", "actor/lr", "critic/rewards/mean", "timing_s/gen", "timing_s/step"):
                if key in fields:
                    val = float(fields[key])
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite {key} on step {n}")
                    step[key] = val
            if step[METRIC] < 0:
                raise ValueError(f"Invalid absolute difference at step {n}")
            steps.append(step)

    vals = [s[METRIC] for s in steps]
    failures = [s["step"] for s in steps if s[METRIC] >= 0.01]
    return {
        "source": path.name,
        "backend_evidence_lines": evidence,
        "missing_evidence": sorted(set(marks) - set(evidence)),
        "completed": len(vals),
        "planned": planned,
        "required": expected,
        "mean": statistics.mean(vals) if vals else None,
        "maximum": max(vals, default=None),
        "steps_at_or_above_0.01": failures,
        "passed": len(vals) >= expected and not failures and set(marks) == set(evidence),
        "steps": steps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--min-steps", type=int, default=500)
    args = parser.parse_args()
    if args.min_steps < 1:
        parser.error("--min-steps must be positive")
    result = audit(args.log, args.min_steps)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
