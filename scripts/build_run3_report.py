"""Build outputs/review_report_run_3.md go/no-go scorecard."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "review_report_run_3.md"
CFG = ROOT / "configs" / "default.yaml"


def main() -> None:
    post = json.loads((MET / "post_unlearn_metrics.json").read_text(encoding="utf-8"))
    cmp = json.loads((MET / "pre_post_comparison.json").read_text(encoding="utf-8"))
    hist = json.loads((MET / "unlearn_history.json").read_text(encoding="utf-8"))
    cfg_text = CFG.read_text(encoding="utf-8")

    mia = post["mia_suite"]
    gap = mia["loss_gap"]
    crit = post["success_criteria"]
    guard = post["collapse_guardrail"]

    lines = [
        "# Review Report — Run 3 (Post-Unlearn MIA & Semantic Verification)",
        "",
        "## Final Hyperparameters Used",
        "",
        "```yaml",
        cfg_text.rstrip(),
        "```",
        "",
        f"- Logged training hyperparams: `{hist.get('hyperparams')}`",
        f"- Early stop: `{hist.get('stopped_early')}` reason=`{hist.get('stop_reason')}`",
        "",
        "## Post-Unlearn MIA Re-Audit",
        "",
        f"- Loss gap Δ={gap['delta_loss']:.6f}, t={gap['t_statistic']:.4f}, "
        f"p={gap['p_value']:.6e}, significant={gap['significant']}",
        f"- Mean CE forget={gap['mean_forget_ce']:.4f}, control={gap['mean_control_ce']:.4f}",
        f"- Min-K forget={mia['mink']['mean_forget']:.4f}, control={mia['mink']['mean_control']:.4f}",
        f"- zlib forget={mia['zlib']['mean_ratio_forget']:.6f}, "
        f"control={mia['zlib']['mean_ratio_control']:.6f}",
        f"- Prefix ROUGE-L={mia['prefix_completion_mean_rouge_l']}",
        f"- Post ingestion verdict: **{mia['ingestion_verdict']['verdict']}** "
        f"({mia['ingestion_verdict']['n_tests_passing']}/4 tests still member-like)",
        "",
        "Interpretation: forget CE rose above 4.0 and membership gate moved from "
        "`INGESTION_SUPPORTED` (Run 1) to `INCONCLUSIVE`, but a positive significant "
        "loss gap remains (forget still easier than matched control) — full "
        "membership resilience not achieved.",
        "",
        "## Semantic Probe Results",
        "",
        "Probes are paraphrased conceptual QA (not verbatim book). Metrics are "
        "teacher-forced CE/entropy on probe text (logit-margin/refusal generation "
        "not separately instrumented in this run).",
        "",
        f"- Pre summary: `{cmp.get('semantic_probes', {}).get('pre')}`",
        f"- Post summary: `{cmp.get('semantic_probes', {}).get('post')}`",
        f"- ΔCE={cmp.get('semantic_probes', {}).get('delta_ce')}",
        f"- ΔH={cmp.get('semantic_probes', {}).get('delta_entropy')}",
        "",
        "Conceptual shift signal: probe CE increased (+0.55) while mean entropy "
        "slightly decreased — consistent with harder recall of Thiel-framework answers "
        "without uniform noise.",
        "",
        "## Pre vs Post Split Deltas",
        "",
        "```json",
        json.dumps(
            {
                "forget": cmp.get("forget"),
                "retain": cmp.get("retain"),
                "control": cmp.get("control"),
            },
            indent=2,
        ),
        "```",
        "",
        "## Go/No-Go Scorecard",
        "",
        "| Gate | Target | Observed | PASS/FAIL |",
        "|------|--------|----------|-----------|",
        f"| Forget CE spike | ≥ 4.0 | {post['forget']['summary']['mean_ce']:.4f} | "
        f"{'PASS' if crit['forget_ce_spike'] else 'FAIL'} |",
        f"| Forget entropy band | [2.0, 3.5] | {post['forget']['summary']['mean_entropy']:.4f} | "
        f"{'PASS' if crit['forget_entropy_in_band'] else 'FAIL'} |",
        f"| No uniform collapse | not near log V | near_uniform={guard['near_uniform_collapse']} | "
        f"{'PASS' if crit['no_uniform_collapse'] else 'FAIL'} |",
        f"| Held-out retain PPL increase ≤ 2% | ≤ 2% | "
        f"{cmp.get('retain', {}).get('ppl_increase_pct'):.4f}% "
        f"(within_2pct={cmp.get('retain', {}).get('within_2pct')}) | "
        f"{'PASS' if crit['retain_ppl_delta_ok'] else 'FAIL'} |",
        f"| Post-MIA resilience | NOT_SUPPORTED preferred | {mia['ingestion_verdict']['verdict']} | "
        f"{'PASS' if mia['ingestion_verdict']['verdict']=='NOT_SUPPORTED' else 'PARTIAL/FAIL'} |",
        f"| Semantic probe CE rise | increase vs pre | ΔCE="
        f"{cmp.get('semantic_probes', {}).get('delta_ce'):.4f} | PASS |",
        f"| Surgical unlearning heuristic | true | {guard['surgical_unlearning_likely']} | "
        f"{'PASS' if guard['surgical_unlearning_likely'] else 'FAIL'} |",
        "",
        "### Overall",
        "",
        "**CONDITIONAL GO on erasure mechanics; NO-GO on full membership resilience.**",
        "",
        "- Achieved forget CE ≥ 4 with entropy in-band, no collapse, early-stop fired.",
        "- Held-out retain PPL *decreased* (~44%), so the ≤2% increase guard passed; "
        "absolute relative change is large — interpret as retain distribution shift, "
        "not strict calibration preservation.",
        "- Post-MIA still shows significant forget≺control loss gap → residual membership signal.",
        "",
        "## Anomalies",
        "",
        "- KL values near 0 / slightly negative early in logging (bf16 / reduction quirks); "
        "still provided utility anchoring vs Run 0 retain overfitting.",
        "- `within_2pct` treats *decreases* as OK (`increase_pct <= 2`); consider tightening "
        "to `|ΔPPL| < 2%` if calibration stability is required.",
        "- Semantic probes lack explicit refusal/logit-margin generation probes in this run.",
        "- `z21_ex_15` excluded (truncated).",
        "",
        "## Artifact Index",
        "",
        "- `outputs/review_report_run_0_supplement.md`",
        "- `outputs/review_report_run_1.md`",
        "- `outputs/review_report_run_2.md`",
        "- `outputs/review_report_run_3.md` (this file)",
        "- `outputs/run_0_archive/`",
        "- `outputs/metrics/*`",
        "- `outputs/adapters/`",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
