"""Build outputs/review_report_run_2.md after KL-anchored unlearning."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "review_report_run_2.md"
CFG = ROOT / "configs" / "default.yaml"


def main() -> None:
    hist = json.loads((MET / "unlearn_history.json").read_text(encoding="utf-8"))
    cfg_text = CFG.read_text(encoding="utf-8")

    lines = [
        "# Review Report — Run 2 (KL-Anchored LoRA Unlearning)",
        "",
        "## Hyperparameters",
        "",
        "```yaml",
        cfg_text.rstrip(),
        "```",
        "",
        f"- Result hyperparams: `{hist.get('hyperparams')}`",
        f"- stopped_early: `{hist.get('stopped_early')}`",
        f"- stop_reason: `{hist.get('stop_reason')}`",
        "",
        "## Training Trajectory",
        "",
        "| epoch | step | forget_ce | retain_ce | kl | loss | grad_mean | grad_groups |",
        "|------:|-----:|----------:|----------:|---:|-----:|----------:|-------------|",
    ]
    for item in hist.get("history", []):
        if "step" in item:
            groups = item.get("grad_norms_by_group") or {}
            gstr = ", ".join(f"{k}:{v:.3f}" for k, v in groups.items())
            lines.append(
                f"| {item.get('epoch')} | {item.get('step')} | "
                f"{item.get('forget_ce'):.4f} | {item.get('retain_ce'):.4f} | "
                f"{(item.get('kl') if item.get('kl') is not None else 0):.4f} | "
                f"{item.get('loss'):.4f} | {item.get('grad_norm_mean'):.4f} | {gstr} |"
            )
        elif "epoch_eval" in item:
            ev = item["epoch_eval"]
            lines.append("")
            lines.append(
                f"**Epoch {ev['epoch']} eval** forget_ce="
                f"{ev['forget_eval']['mean_ce']:.4f}, "
                f"heldout_retain_ppl={ev['retain_eval_heldout']['mean_perplexity']:.4f}, "
                f"heldout_ppl_increase_pct={ev['heldout_retain_ppl_increase_pct']:.4f}, "
                f"forget_H≈{ev['mean_forget_entropy_sample']:.4f}"
            )
            lines.append("")
            lines.append(
                "| epoch | step | forget_ce | retain_ce | kl | loss | grad_mean | grad_groups |"
            )
            lines.append(
                "|------:|-----:|----------:|----------:|---:|-----:|----------:|-------------|"
            )

    lines.extend(
        [
            "",
            "## Final Metrics",
            "",
            f"- final_forget: `{hist.get('final_forget')}`",
            f"- final_retain_eval: `{hist.get('final_retain_eval')}`",
            f"- baseline_retain_eval: `{hist.get('baseline_retain_eval')}`",
            "",
            "## Module-Group Gradient Norms",
            "",
            "See `grad_norms_by_group` columns above "
            "(`gated_deltanet_linear_attn` / `full_attention` / `mlp` / `other`).",
            "",
            "## Notes",
            "",
            "- Early stop triggered when forget CE ≥ 4.0, entropy in band, "
            "and held-out retain PPL increase ≤ 2%.",
            "- In this run held-out retain PPL decreased vs baseline (negative increase %), "
            "so the retain guardrail passed while forget CE crossed target.",
            "",
        ]
    )
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
