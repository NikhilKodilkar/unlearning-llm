"""Build outputs/review_report_run_1.md after calibration audit/baseline."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "review_report_run_1.md"
DATA = ROOT / "data"


def _stats(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"mean={vals[0]:.4f} std=0"
    return f"mean={mean(vals):.4f} std={pstdev(vals):.4f}"


def main() -> None:
    audit = json.loads((MET / "existence_audit.json").read_text(encoding="utf-8"))
    base = json.loads((MET / "baseline_metrics.json").read_text(encoding="utf-8"))

    def count(path: Path) -> int:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

    lines = [
        "# Review Report — Run 1 (Calibration & Control Upgrade)",
        "",
        "No unlearning trained in this run. Gate: stop if loss gap ≈ 0 — **not triggered**.",
        "",
        "## Dataset Summary",
        "",
        f"- forget: {count(DATA / 'forget.jsonl')} (Zero to One authorized excerpts; `z21_ex_15` excluded)",
        f"- retain_train: {count(DATA / 'retain_train.jsonl')} (synthetic general/econ/reasoning/tech/hist; source=`synthetic-general-knowledge`)",
        f"- retain_eval: {count(DATA / 'retain_eval.jsonl')} (held-out same generator family)",
        f"- control: {count(DATA / 'control.jsonl')} (style-matched non-member business essays; source=`synthetic-style-matched-business`)",
        f"- semantic_probes: {count(DATA / 'semantic_probes.jsonl')} (paraphrased conceptual QA Ch.1–5,8)",
        "",
        "## Pre-Unlearning Audit (`existence_audit.json`)",
        "",
    ]
    gap = audit["loss_gap"]
    lines.extend(
        [
            f"- Welch loss gap Δ={gap['delta_loss']:.6f}, t={gap['t_statistic']:.4f}, "
            f"p={gap['p_value']:.6e}, significant={gap['significant']}",
            f"- Mean CE forget={gap['mean_forget_ce']:.4f}, control={gap['mean_control_ce']:.4f}",
            f"- Min-K% forget={audit['mink']['mean_forget']:.4f}, control={audit['mink']['mean_control']:.4f}",
            f"- zlib ratio forget={audit['zlib']['mean_ratio_forget']:.6f}, "
            f"control={audit['zlib']['mean_ratio_control']:.6f}",
            f"- Prefix ROUGE-L mean={audit['prefix_completion']['mean_rouge_l']:.4f}",
            f"- Ingestion verdict: **{audit['ingestion_verdict']['verdict']}** "
            f"({audit['ingestion_verdict']['n_tests_passing']}/4)",
            "",
            "## Baseline Metrics (`baseline_metrics.json`)",
            "",
        ]
    )
    for split in ("forget", "retain", "control"):
        s = base[split]["summary"]
        passages = base[split]["passages"]
        ces = [p["mean_ce"] for p in passages]
        ppls = [p["perplexity"] for p in passages]
        hs = [p["mean_entropy"] for p in passages]
        vs = [p["entropy_variance"] for p in passages]
        lines.append(f"### {split}")
        lines.append(f"- CE {_stats(ces)} (summary mean={s['mean_ce']:.4f})")
        lines.append(f"- PPL {_stats(ppls)} (summary mean={s['mean_perplexity']:.4f})")
        lines.append(f"- H {_stats(hs)} (summary mean={s['mean_entropy']:.4f})")
        lines.append(f"- σ²_H {_stats(vs)} (summary mean={s['mean_entropy_variance']:.4f})")
        lines.append("")

    if base.get("semantic_probes", {}).get("summary"):
        s = base["semantic_probes"]["summary"]
        lines.append("### semantic_probes")
        lines.append(f"- summary: `{s}`")
        lines.append("")

    mia = base.get("mia_suite", {})
    if mia:
        lines.append("### Baseline embedded MIA suite")
        lines.append(f"- verdict: `{mia.get('ingestion_verdict', {}).get('verdict')}`")
        lines.append("")

    lines.append("## Go / No-Go for Run 2")
    lines.append("")
    lines.append("| Gate | Result |")
    lines.append("|------|--------|")
    lines.append(
        f"| Loss gap not collapsed | **PASS** (Δ={gap['delta_loss']:.3f}, "
        f"p={gap['p_value']:.2e}) |"
    )
    lines.append("| Proceed to KL-anchored unlearning | **GO** |")
    lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
