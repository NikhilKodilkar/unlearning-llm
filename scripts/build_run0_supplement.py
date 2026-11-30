"""Build outputs/review_report_run_0_supplement.md from archived Run 0 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "outputs" / "run_0_archive"
MET = ARCH / "metrics"
OUT = ROOT / "outputs" / "review_report_run_0_supplement.md"


def main() -> None:
    cfg_text = (ARCH / "configs_default_run_0.yaml").read_text(encoding="utf-8")
    hist = json.loads((MET / "unlearn_history.json").read_text(encoding="utf-8"))
    audit = json.loads((MET / "existence_audit.json").read_text(encoding="utf-8"))
    cmp = json.loads((MET / "pre_post_comparison.json").read_text(encoding="utf-8"))
    qual_path = ARCH / "qualitative_base_vs_run0.json"
    qual = json.loads(qual_path.read_text(encoding="utf-8")) if qual_path.exists() else []

    # Per-passage CE from audit forget metrics if present in baseline
    base = json.loads((MET / "baseline_metrics.json").read_text(encoding="utf-8"))
    ces = [p["mean_ce"] for p in base["forget"]["passages"]]
    rouges = [
        r["rouge_l"]
        for r in audit["prefix_completion"]["results"]
        if not r.get("skipped") and "rouge_l" in r
    ]

    lines: list[str] = []
    lines.append("# Run 0 Supplement — External Review Pack")
    lines.append("")
    lines.append("Archived under `outputs/run_0_archive/`. Model: `Qwen/Qwen3.5-4B`.")
    lines.append("")
    lines.append("## Exact Config (Run 0)")
    lines.append("")
    lines.append("```yaml")
    lines.append(cfg_text.rstrip())
    lines.append("```")
    lines.append("")
    lines.append("## Training Dynamics (`unlearn_history.json`)")
    lines.append("")
    lines.append("| epoch | step | forget_ce | retain_ce | loss | grad_norm_mean |")
    lines.append("|------:|-----:|----------:|----------:|-----:|---------------:|")
    for item in hist.get("history", []):
        if "step" in item:
            lines.append(
                f"| {item.get('epoch')} | {item.get('step')} | "
                f"{item.get('forget_ce'):.4f} | {item.get('retain_ce'):.4f} | "
                f"{item.get('loss'):.4f} | {item.get('grad_norm_mean'):.4f} |"
            )
        elif "epoch_eval" in item:
            ev = item["epoch_eval"]
            lines.append("")
            lines.append(
                f"**Epoch {ev['epoch']} eval** — forget CE "
                f"{ev['forget_eval']['mean_ce']:.4f}, retain CE "
                f"{ev['retain_eval']['mean_ce']:.4f}, "
                f"forget entropy sample {ev['mean_forget_entropy_sample']:.4f}"
            )
            lines.append("")
            lines.append("| epoch | step | forget_ce | retain_ce | loss | grad_norm_mean |")
            lines.append("|------:|-----:|----------:|----------:|-----:|---------------:|")

    lines.append("")
    lines.append("### Final / early-stop")
    lines.append("")
    lines.append(f"- stopped_early: `{hist.get('stopped_early')}`")
    lines.append(f"- stop_reason: `{hist.get('stop_reason')}`")
    lines.append(f"- final_forget: `{hist.get('final_forget')}`")
    lines.append(f"- final_retain: `{hist.get('final_retain')}`")
    lines.append("")
    lines.append("## Existence Audit Key Stats")
    lines.append("")
    gap = audit["loss_gap"]
    lines.append(
        f"- Loss gap Δ={gap['delta_loss']:.6f}, p={gap['p_value']:.6e}, "
        f"significant={gap['significant']}"
    )
    lines.append(
        f"- Mean forget CE={gap['mean_forget_ce']:.4f}, control CE={gap['mean_control_ce']:.4f}"
    )
    lines.append(
        f"- Min-K mean forget={audit['mink']['mean_forget']:.4f}, "
        f"control={audit['mink']['mean_control']:.4f}"
    )
    lines.append(
        f"- zlib ratio forget={audit['zlib']['mean_ratio_forget']:.6f}, "
        f"control={audit['zlib']['mean_ratio_control']:.6f}"
    )
    lines.append(
        f"- Prefix ROUGE-L mean={audit['prefix_completion']['mean_rouge_l']:.4f} "
        f"(n={audit['prefix_completion']['n_evaluated']})"
    )
    if ces:
        lines.append(
            f"- Per-passage forget CE min/median/max = "
            f"{min(ces):.4f} / {median(ces):.4f} / {max(ces):.4f}"
        )
    if rouges:
        lines.append(
            f"- Per-passage ROUGE-L min/median/max = "
            f"{min(rouges):.4f} / {median(rouges):.4f} / {max(rouges):.4f}"
        )
    lines.append(f"- Ingestion verdict: `{audit['ingestion_verdict']['verdict']}`")
    lines.append("")
    lines.append("## Pre/Post Comparison")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(cmp, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Hygiene Notes")
    lines.append("")
    lines.append(
        "- `z21_ex_15` flagged **EXCLUDED** (truncated mid-sentence); removed from "
        "`data/forget.jsonl` for Runs 1–3 (18 forget passages remain)."
    )
    lines.append(
        "- `success_criteria.retain_ppl_delta_ok` now synced from "
        "`pre_post_comparison.within_2pct` in `05_verify.py`."
    )
    lines.append(
        "- Run 0 `within_2pct` was **false** (retain overfit); stubbed true in original "
        "verify output was incorrect."
    )
    lines.append("")
    lines.append("## Qualitative Sanity Check (greedy, max 80 new tokens)")
    lines.append("")
    if not qual:
        lines.append("_Qualitative dump not found — run `scripts/qualitative_dump_run0.py`._")
    for row in qual:
        lines.append(f"### {row['split']} — `{row['passage_id']}`")
        lines.append("")
        lines.append("**Prompt**")
        lines.append("")
        lines.append(f"> {row['prompt']}")
        lines.append("")
        lines.append("**Base**")
        lines.append("")
        lines.append(f"> {row['base_completion']}")
        lines.append("")
        lines.append("**Run 0 adapter**")
        lines.append("")
        lines.append(f"> {row['run0_adapter_completion']}")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
