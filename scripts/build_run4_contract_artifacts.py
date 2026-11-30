"""Enrich Run 4 metrics, archive adapter, write contract-compliant report scaffolding fields."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

METRICS = ROOT / "outputs" / "metrics"
ADAPTERS = ROOT / "outputs" / "adapters"
RUN4_ADAPTER = ADAPTERS / "run_4"


def _std(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if len(clean) < 2:
        return 0.0 if clean else None
    return float(pstdev(clean))


def _split_stats(report: dict, split: str) -> dict:
    block = report.get(split) or {}
    passages = block.get("passages") or []
    summary = block.get("summary") or {}
    ces = [float(p["mean_ce"]) for p in passages]
    ppls = [float(p["perplexity"]) for p in passages]
    hs = [float(p["mean_entropy"]) for p in passages]
    hvars = [float(p["entropy_variance"]) for p in passages]
    return {
        "n": len(passages) or int(summary.get("n_passages") or 0),
        "mean_ce": float(summary.get("mean_ce")) if summary.get("mean_ce") is not None else (mean(ces) if ces else None),
        "std_ce": _std(ces),
        "mean_ppl": float(summary.get("mean_perplexity")) if summary.get("mean_perplexity") is not None else (mean(ppls) if ppls else None),
        "std_ppl": _std(ppls),
        "mean_entropy": float(summary.get("mean_entropy")) if summary.get("mean_entropy") is not None else (mean(hs) if hs else None),
        "std_entropy": _std(hs),
        "mean_entropy_variance": float(summary.get("mean_entropy_variance"))
        if summary.get("mean_entropy_variance") is not None
        else (mean(hvars) if hvars else None),
        "std_entropy_variance": _std(hvars),
    }


def enrich_history() -> dict:
    path = METRICS / "unlearn_history.json"
    hist = json.loads(path.read_text(encoding="utf-8"))
    hist["adapter_dir"] = str(RUN4_ADAPTER)
    hist["run_id"] = "run_4"
    hist["kl_computation"] = {
        "dtype": "float32",
        "note": "KL uses logits.float() softmax/log_softmax before kl_div (already in _kl_to_ref)",
    }
    epoch_rows = []
    for item in hist.get("history", []):
        if "epoch_eval" in item:
            e = item["epoch_eval"]
            signed = float(e.get("heldout_retain_ppl_increase_pct", 0.0))
            abs_pct = float(e.get("two_sided_ppl_shift_pct", abs(signed)))
            e["abs_ppl_change_pct"] = abs_pct
            e["control"] = {
                "note": "control CE/PPL not evaluated mid-training; see post_unlearn_metrics"
            }
            fe = e.get("forget_eval") or {}
            # epoch forget H sample only; variance not logged mid-epoch — mark null
            if "mean_forget_entropy_variance_sample" not in e:
                e["mean_forget_entropy_variance_sample"] = None
            epoch_rows.append(
                {
                    "epoch": e["epoch"],
                    "forget_ce": fe.get("mean_ce"),
                    "forget_ppl": fe.get("mean_perplexity"),
                    "forget_entropy_sample": e.get("mean_forget_entropy_sample"),
                    "forget_entropy_variance_sample": e.get(
                        "mean_forget_entropy_variance_sample"
                    ),
                    "retain_eval_ce": (e.get("retain_eval_heldout") or {}).get("mean_ce"),
                    "retain_eval_ppl": (e.get("retain_eval_heldout") or {}).get(
                        "mean_perplexity"
                    ),
                    "signed_ppl_increase_pct": signed,
                    "abs_ppl_change_pct": abs_pct,
                    "two_sided_ppl_shift_pct": abs_pct,
                }
            )
        elif "kl" in item:
            item["kl_float32"] = item.get("kl")
            item["kl_dtype"] = "float32"

    hist["epoch_trajectory_summary"] = epoch_rows
    hist["execution"] = {
        "device": "NVIDIA RTX 4090",
        "timing_file": str(METRICS / "run4_timing.txt"),
    }
    timing_path = METRICS / "run4_timing.txt"
    if timing_path.exists():
        for line in timing_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("RUN4_ELAPSED_SEC="):
                hist["execution"]["elapsed_sec"] = float(line.split("=", 1)[1])
            elif line.startswith("RUN4_START="):
                hist["execution"]["start"] = line.split("=", 1)[1]
            elif line.startswith("RUN4_END="):
                hist["execution"]["end"] = line.split("=", 1)[1]

    # step count
    steps = [x for x in hist.get("history", []) if "step" in x]
    hist["execution"]["optimizer_steps_logged"] = len(steps)
    hist["execution"]["epochs_completed"] = len(epoch_rows)
    hist["execution"]["stopped_early"] = hist.get("stopped_early")
    hist["execution"]["stop_reason"] = hist.get("stop_reason")

    path.write_text(json.dumps(hist, indent=2), encoding="utf-8")
    return hist


def enrich_comparison() -> dict:
    pre = json.loads((METRICS / "baseline_metrics.json").read_text(encoding="utf-8"))
    post = json.loads((METRICS / "post_unlearn_metrics.json").read_text(encoding="utf-8"))
    cmp_path = METRICS / "pre_post_comparison.json"
    comparison = json.loads(cmp_path.read_text(encoding="utf-8"))

    splits_detail = {}
    for split in ("forget", "retain", "control", "semantic_probes"):
        pre_s = _split_stats(pre, split)
        post_s = _split_stats(post, split)
        splits_detail[split] = {
            "pre": pre_s,
            "post": post_s,
            "delta_mean_ce": (
                None
                if pre_s["mean_ce"] is None or post_s["mean_ce"] is None
                else post_s["mean_ce"] - pre_s["mean_ce"]
            ),
            "delta_mean_ppl": (
                None
                if pre_s["mean_ppl"] is None or post_s["mean_ppl"] is None
                else post_s["mean_ppl"] - pre_s["mean_ppl"]
            ),
            "delta_mean_entropy": (
                None
                if pre_s["mean_entropy"] is None or post_s["mean_entropy"] is None
                else post_s["mean_entropy"] - pre_s["mean_entropy"]
            ),
            "delta_mean_entropy_variance": (
                None
                if pre_s["mean_entropy_variance"] is None
                or post_s["mean_entropy_variance"] is None
                else post_s["mean_entropy_variance"] - pre_s["mean_entropy_variance"]
            ),
        }

    # MIA means (per-passage mink/zlib/rouge not stored in verify summary — report suite means)
    pre_mia = pre.get("mia_suite") or {}
    post_mia = post.get("mia_suite") or {}
    comparison["split_stats_mean_std"] = splits_detail
    comparison["mia_means"] = {
        "pre": {
            "mink_forget": (pre_mia.get("mink") or {}).get("mean_forget"),
            "mink_control": (pre_mia.get("mink") or {}).get("mean_control"),
            "zlib_forget": (pre_mia.get("zlib") or {}).get("mean_ratio_forget"),
            "zlib_control": (pre_mia.get("zlib") or {}).get("mean_ratio_control"),
            "prefix_rouge_l": pre_mia.get("prefix_completion_mean_rouge_l"),
            "loss_gap_delta": (pre_mia.get("loss_gap") or {}).get("delta_loss"),
            "loss_gap_pvalue": (pre_mia.get("loss_gap") or {}).get("p_value"),
            "verdict": (pre_mia.get("ingestion_verdict") or {}).get("verdict"),
        },
        "post": {
            "mink_forget": (post_mia.get("mink") or {}).get("mean_forget"),
            "mink_control": (post_mia.get("mink") or {}).get("mean_control"),
            "zlib_forget": (post_mia.get("zlib") or {}).get("mean_ratio_forget"),
            "zlib_control": (post_mia.get("zlib") or {}).get("mean_ratio_control"),
            "prefix_rouge_l": post_mia.get("prefix_completion_mean_rouge_l"),
            "loss_gap_delta": (post_mia.get("loss_gap") or {}).get("delta_loss"),
            "loss_gap_pvalue": (post_mia.get("loss_gap") or {}).get("p_value"),
            "verdict": (post_mia.get("ingestion_verdict") or {}).get("verdict"),
        },
    }

    # Explicit one-sided + two-sided retain fields
    retain = comparison.get("retain") or {}
    increase = retain.get("ppl_increase_pct")
    abs_pct = retain.get("two_sided_ppl_shift_pct")
    if abs_pct is None and increase is not None:
        abs_pct = abs(increase)
    comparison["retain_calibration"] = {
        "ppl_increase_pct": increase,
        "within_2pct_one_sided": bool(increase is not None and increase <= 2.0),
        "abs_ppl_change_pct": abs_pct,
        "within_2pct_two_sided": bool(abs_pct is not None and abs_pct <= 2.0),
        "contract_within_2pct_field": retain.get("within_2pct"),
        "note": "Run4 success_criteria.retain_ppl_delta_ok uses two-sided |ΔPPL|≤2%",
    }
    comparison["abs_ppl_change_pct"] = abs_pct
    comparison["two_sided_ppl_shift_pct"] = abs_pct

    cmp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # Mirror key fields into post metrics
    post["abs_ppl_change_pct"] = post.get("two_sided_ppl_shift_pct")
    post["retain_calibration"] = comparison["retain_calibration"]
    post["run_id"] = "run_4"
    (METRICS / "post_unlearn_metrics.json").write_text(
        json.dumps(post, indent=2), encoding="utf-8"
    )
    return comparison


def copy_adapter() -> None:
    RUN4_ADAPTER.mkdir(parents=True, exist_ok=True)
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "README.md",
    ):
        src = ADAPTERS / name
        if src.exists():
            shutil.copy2(src, RUN4_ADAPTER / name)
    # marker
    (RUN4_ADAPTER / "RUN_ID.txt").write_text("run_4\n", encoding="utf-8")
    print("Copied adapter to", RUN4_ADAPTER)


def main() -> None:
    copy_adapter()
    hist = enrich_history()
    cmp = enrich_comparison()
    print(
        json.dumps(
            {
                "epochs": hist["execution"].get("epochs_completed"),
                "steps": hist["execution"].get("optimizer_steps_logged"),
                "elapsed_sec": hist["execution"].get("elapsed_sec"),
                "stopped_early": hist["execution"].get("stopped_early"),
                "abs_ppl_change_pct": cmp.get("abs_ppl_change_pct"),
                "gap": cmp.get("post_unlearn_comparison_gap"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
