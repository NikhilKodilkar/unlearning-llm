"""Step 6: Post-unlearning verification + pre/post comparison (full MIA)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.audit import save_json
from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer
from unlearning.verify import compare_pre_post, load_unlearned_model, run_verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-unlearning verification")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Override adapter directory (default: config ADAPTER_DIR)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else cfg.adapter_dir

    tokenizer = load_tokenizer(cfg)
    base, device = load_base_model(cfg)
    model = load_unlearned_model(base, adapter_dir)

    baseline_ppl = None
    pre_path = cfg.metrics_dir / "baseline_metrics.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        try:
            baseline_ppl = float(pre["retain"]["summary"]["mean_perplexity"])
        except (KeyError, TypeError, ValueError):
            baseline_ppl = None

    report = run_verification(
        model,
        tokenizer,
        cfg,
        device,
        tag="post",
        baseline_retain_eval_ppl=baseline_ppl,
    )
    out = cfg.metrics_dir / "post_unlearn_metrics.json"
    save_json(out, report)
    print(f"Wrote {out}")
    print("success_criteria:", report["success_criteria"])
    print("collapse_guardrail:", report["collapse_guardrail"])
    print("post_mia_verdict:", report["mia_suite"]["ingestion_verdict"]["verdict"])
    if report.get("semantic_probes", {}).get("summary"):
        print("semantic_probes:", report["semantic_probes"]["summary"])

    if pre_path.exists():
        cmp_path = cfg.metrics_dir / "pre_post_comparison.json"
        es = cfg.unlearning.early_stop
        comparison = compare_pre_post(
            pre_path,
            out,
            cmp_path,
            max_retain_ppl_increase_pct=es.max_retain_ppl_increase_pct,
            max_retain_ppl_abs_shift_pct=getattr(
                es, "max_retain_ppl_abs_shift_pct", es.max_retain_ppl_increase_pct
            ),
            two_sided_retain_ppl=bool(getattr(es, "two_sided_retain_ppl", True)),
        )
        # Soft band (e.g. 15%) for retain_ppl_delta_ok; within_2pct stays strict diagnostic
        retain_block = comparison.get("retain") or {}
        soft_ok = retain_block.get("soft_abs_ppl_band_ok")
        within = retain_block.get("within_2pct")
        if soft_ok is not None:
            report["success_criteria"]["retain_ppl_delta_ok"] = bool(soft_ok)
            report["success_criteria"]["retain_ppl_source"] = (
                "pre_post_comparison.soft_abs_ppl_band_ok"
            )
            report["success_criteria"]["within_2pct_diagnostic"] = (
                bool(within) if within is not None else None
            )
            save_json(out, report)
        elif within is not None:
            report["success_criteria"]["retain_ppl_delta_ok"] = bool(within)
            report["success_criteria"]["retain_ppl_source"] = "pre_post_comparison.within_2pct"
            save_json(out, report)
        print(f"Wrote {cmp_path}")
        print(
            {
                "forget_delta_ce": comparison.get("forget", {}).get("delta_ce"),
                "two_sided_ppl_shift_pct": comparison.get("two_sided_ppl_shift_pct"),
                "retain_within_2pct": comparison.get("retain", {}).get("within_2pct"),
                "retain_ppl_delta_ok": report["success_criteria"]["retain_ppl_delta_ok"],
                "post_unlearn_comparison_gap": comparison.get(
                    "post_unlearn_comparison_gap"
                ),
                "comparison_gap_reduction": comparison.get("comparison_gap_reduction"),
                "semantic_delta_ce": comparison.get("semantic_probes", {}).get("delta_ce"),
                "post_mia": comparison.get("post_mia_suite", {})
                .get("ingestion_verdict", {})
                .get("verdict"),
            }
        )


if __name__ == "__main__":
    main()
