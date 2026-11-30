"""Post-unlearning verification: metrics, full MIA suite, semantic probes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from tqdm import tqdm

from .audit import build_ingestion_verdict, prefix_completion_probe, save_json
from .config import AppConfig
from .datasets import load_jsonl
from .metrics import collapse_guardrail, compute_passage_metrics, summarize_split
from .mia import loss_gap_test, mink_prob, zlib_ratio


def load_unlearned_model(base_model, adapter_dir: Path) -> PeftModel:
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    return model


@torch.no_grad()
def collect_split_metrics(
    model,
    tokenizer,
    passages,
    cfg: AppConfig,
    device: torch.device,
) -> list:
    out = []
    label = passages[0].split if passages else "empty"
    for p in tqdm(passages, desc=f"metrics-{label}"):
        out.append(
            compute_passage_metrics(
                model,
                tokenizer,
                p.text,
                p.id,
                p.split,
                max_length=cfg.max_seq_length,
                device=device,
            )
        )
    return out


def _mia_block(
    model,
    tokenizer,
    forget,
    control,
    cfg: AppConfig,
    device: torch.device,
) -> dict[str, Any]:
    forget_m = collect_split_metrics(model, tokenizer, forget, cfg, device)
    control_m = collect_split_metrics(model, tokenizer, control, cfg, device)

    gap = loss_gap_test(
        [m.mean_ce for m in forget_m],
        [m.mean_ce for m in control_m],
        alpha=cfg.audit.loss_gap_alpha,
    )
    mink_f = [
        mink_prob(
            model,
            tokenizer,
            p.text,
            p.id,
            p.split,
            mink_ratio=cfg.audit.mink_ratio,
            max_length=cfg.max_seq_length,
            device=device,
        ).to_dict()
        for p in tqdm(forget, desc="mink-forget")
    ]
    mink_c = [
        mink_prob(
            model,
            tokenizer,
            p.text,
            p.id,
            p.split,
            mink_ratio=cfg.audit.mink_ratio,
            max_length=cfg.max_seq_length,
            device=device,
        ).to_dict()
        for p in tqdm(control, desc="mink-control")
    ]
    zlib_f = [
        zlib_ratio(
            model,
            tokenizer,
            p.text,
            p.id,
            p.split,
            max_length=cfg.max_seq_length,
            device=device,
        ).to_dict()
        for p in tqdm(forget, desc="zlib-forget")
    ]
    zlib_c = [
        zlib_ratio(
            model,
            tokenizer,
            p.text,
            p.id,
            p.split,
            max_length=cfg.max_seq_length,
            device=device,
        ).to_dict()
        for p in tqdm(control, desc="zlib-control")
    ]
    prefix = prefix_completion_probe(model, tokenizer, forget, cfg, device)
    rouge = [r["rouge_l"] for r in prefix if not r.get("skipped") and "rouge_l" in r]

    mia_report = {
        "loss_gap": gap,
        "forget_summary": summarize_split(forget_m),
        "control_summary": summarize_split(control_m),
        "prefix_completion": {
            "results": prefix,
            "mean_rouge_l": float(sum(rouge) / len(rouge)) if rouge else None,
            "n_evaluated": len(rouge),
        },
        "mink": {
            "forget": mink_f,
            "control": mink_c,
            "mean_forget": float(
                sum(r["mink_mean_logprob"] for r in mink_f) / max(len(mink_f), 1)
            ),
            "mean_control": float(
                sum(r["mink_mean_logprob"] for r in mink_c) / max(len(mink_c), 1)
            ),
        },
        "zlib": {
            "forget": zlib_f,
            "control": zlib_c,
            "mean_ratio_forget": float(
                sum(r["zlib_ratio"] for r in zlib_f) / max(len(zlib_f), 1)
            ),
            "mean_ratio_control": float(
                sum(r["zlib_ratio"] for r in zlib_c) / max(len(zlib_c), 1)
            ),
        },
    }
    mia_report["ingestion_verdict"] = build_ingestion_verdict(mia_report, cfg, forget)
    # Also keep passage metrics for outer report reuse
    mia_report["_forget_metrics"] = forget_m
    mia_report["_control_metrics"] = control_m
    return mia_report


def run_verification(
    model,
    tokenizer,
    cfg: AppConfig,
    device: torch.device,
    tag: str = "post",
    baseline_retain_eval_ppl: float | None = None,
) -> dict[str, Any]:
    forget = load_jsonl(cfg.forget_path)
    retain_eval = load_jsonl(cfg.retain_eval_path)
    if not retain_eval and cfg.retain_path.exists():
        retain_eval = load_jsonl(cfg.retain_path)
    control = load_jsonl(cfg.control_path)
    probes = []
    if cfg.semantic_probes_path.exists():
        probes = load_jsonl(cfg.semantic_probes_path)

    # Full MIA suite (includes forget/control CE metrics)
    mia = _mia_block(model, tokenizer, forget, control, cfg, device)
    forget_m = mia.pop("_forget_metrics")
    control_m = mia.pop("_control_metrics")
    forget_sum = summarize_split(forget_m)
    control_sum = summarize_split(control_m)

    retain_m = collect_split_metrics(model, tokenizer, retain_eval, cfg, device)
    retain_sum = summarize_split(retain_m)

    probe_m = []
    if probes:
        probe_m = collect_split_metrics(model, tokenizer, probes, cfg, device)
    probe_sum = summarize_split(probe_m) if probe_m else None

    vocab_size = getattr(model.config, "vocab_size", None)
    if vocab_size is None and hasattr(model, "get_base_model"):
        vocab_size = model.get_base_model().config.vocab_size
    if vocab_size is None:
        vocab_size = len(tokenizer)

    guard = collapse_guardrail(
        forget_mean_entropy=forget_sum["mean_entropy"],
        control_mean_entropy=control_sum["mean_entropy"],
        forget_entropy_var=forget_sum["mean_entropy_variance"],
        control_entropy_var=control_sum["mean_entropy_variance"],
        vocab_size=int(vocab_size),
    )

    es = cfg.unlearning.early_stop
    max_pct = es.max_retain_ppl_increase_pct
    max_abs = getattr(es, "max_retain_ppl_abs_shift_pct", max_pct)
    two_sided = bool(getattr(es, "two_sided_retain_ppl", True))
    retain_ppl_ok = True
    retain_ppl_increase_pct = None
    two_sided_ppl_shift_pct = None
    if baseline_retain_eval_ppl is not None and baseline_retain_eval_ppl > 0:
        retain_ppl_increase_pct = (
            100.0
            * (retain_sum["mean_perplexity"] - baseline_retain_eval_ppl)
            / baseline_retain_eval_ppl
        )
        two_sided_ppl_shift_pct = abs(retain_ppl_increase_pct)
        # Soft calibration band (early-stop success threshold, e.g. 15%)
        if two_sided:
            retain_ppl_ok = two_sided_ppl_shift_pct <= max_abs
        else:
            retain_ppl_ok = retain_ppl_increase_pct <= max_pct

    # Post-unlearn membership comparison gap (forget vs control loss gap)
    loss_gap = mia["loss_gap"]
    delta_raw = loss_gap.get("delta_loss", loss_gap.get("delta"))
    p_raw = loss_gap.get("p_value", loss_gap.get("pvalue"))
    post_unlearn_comparison_gap = {
        "delta": float(delta_raw) if delta_raw is not None else None,
        "delta_loss": float(delta_raw) if delta_raw is not None else None,
        "pvalue": float(p_raw) if p_raw is not None else None,
        "p_value": float(p_raw) if p_raw is not None else None,
        "significant": bool(loss_gap.get("significant"))
        if loss_gap.get("significant") is not None
        else None,
        "mean_forget_ce": float(forget_sum["mean_ce"]),
        "mean_control_ce": float(control_sum["mean_ce"]),
        # Positive => forget harder than control (membership inverted / erased)
        "forget_minus_control_ce": float(
            forget_sum["mean_ce"] - control_sum["mean_ce"]
        ),
        # Convention used in audit: control_mean - forget_mean (positive => member)
        "control_minus_forget_ce": float(
            control_sum["mean_ce"] - forget_sum["mean_ce"]
        ),
    }

    criteria = {
        "forget_ce_spike": forget_sum["mean_ce"] >= 4.0,
        "forget_entropy_in_band": 2.0 <= forget_sum["mean_entropy"] <= 3.5,
        "no_uniform_collapse": not guard["near_uniform_collapse"],
        "retain_ppl_delta_ok": bool(retain_ppl_ok),
        "membership_resilience_hint": mia["ingestion_verdict"]["verdict"]
        in ("NOT_SUPPORTED", "INCONCLUSIVE"),
    }

    rouge = mia["prefix_completion"]["mean_rouge_l"]

    report = {
        "tag": tag,
        "model_id": cfg.model_id,
        "forget": {
            "summary": forget_sum,
            "passages": [m.to_dict() for m in forget_m],
        },
        "retain": {
            "summary": retain_sum,
            "passages": [m.to_dict() for m in retain_m],
            "split": "retain_eval_heldout",
        },
        "control": {
            "summary": control_sum,
            "passages": [m.to_dict() for m in control_m],
        },
        "semantic_probes": {
            "summary": probe_sum,
            "passages": [m.to_dict() for m in probe_m] if probe_m else [],
            "n": len(probe_m),
        },
        "collapse_guardrail": guard,
        "mia_suite": {
            "loss_gap": mia["loss_gap"],
            "mink": {
                "mean_forget": mia["mink"]["mean_forget"],
                "mean_control": mia["mink"]["mean_control"],
            },
            "zlib": {
                "mean_ratio_forget": mia["zlib"]["mean_ratio_forget"],
                "mean_ratio_control": mia["zlib"]["mean_ratio_control"],
            },
            "prefix_completion_mean_rouge_l": rouge,
            "ingestion_verdict": mia["ingestion_verdict"],
        },
        "loss_gap_vs_control": mia["loss_gap"],
        "mink": {
            "mean_forget": mia["mink"]["mean_forget"],
            "mean_control": mia["mink"]["mean_control"],
        },
        "prefix_completion_mean_rouge_l": rouge,
        "success_criteria": criteria,
        "retain_ppl_increase_pct_vs_baseline": retain_ppl_increase_pct,
        "two_sided_ppl_shift_pct": two_sided_ppl_shift_pct,
        "post_unlearn_comparison_gap": post_unlearn_comparison_gap,
        "thresholds_reference": {
            "forget_ce_target": ">= 4.0",
            "forget_entropy_band": "[2.0, 3.5] nats",
            "retain_ppl_delta": (
                f"|ΔPPL| ≤ {max_abs}% on held-out retain_eval"
                if two_sided
                else f"increase ≤ {max_pct}% on held-out retain_eval"
            ),
            "two_sided_retain_ppl": two_sided,
            "post_mia": "prefer NOT_SUPPORTED / INCONCLUSIVE vs control",
        },
    }
    return report


def compare_pre_post(
    pre_path: Path,
    post_path: Path,
    out_path: Path,
    max_retain_ppl_increase_pct: float = 2.0,
    max_retain_ppl_abs_shift_pct: float | None = None,
    two_sided_retain_ppl: bool = True,
) -> dict[str, Any]:
    with pre_path.open("r", encoding="utf-8") as handle:
        pre = json.load(handle)
    with post_path.open("r", encoding="utf-8") as handle:
        post = json.load(handle)

    def _get(report: dict, split: str, key: str) -> float:
        if split in report and isinstance(report[split], dict) and "summary" in report[split]:
            summary = report[split]["summary"]
            if summary is None:
                raise KeyError(f"{split}.summary is null")
            return float(summary[key])
        alt = f"{split}_summary"
        if alt in report:
            return float(report[alt][key])
        raise KeyError(f"Cannot find {split}.{key} in report")

    comparison: dict[str, Any] = {
        "pre_tag": pre.get("tag"),
        "post_tag": post.get("tag"),
    }

    for split in ("forget", "retain", "control"):
        try:
            comparison[split] = {
                "delta_ce": _get(post, split, "mean_ce") - _get(pre, split, "mean_ce"),
                "delta_entropy": _get(post, split, "mean_entropy")
                - _get(pre, split, "mean_entropy"),
                "delta_ppl": _get(post, split, "mean_perplexity")
                - _get(pre, split, "mean_perplexity"),
                "delta_entropy_var": _get(post, split, "mean_entropy_variance")
                - _get(pre, split, "mean_entropy_variance"),
            }
        except KeyError:
            comparison[split] = {"missing_in_pre_or_post": True}

    abs_limit = (
        max_retain_ppl_abs_shift_pct
        if max_retain_ppl_abs_shift_pct is not None
        else max_retain_ppl_increase_pct
    )

    if "retain" in comparison and "delta_ppl" in comparison["retain"]:
        try:
            pre_ppl = _get(pre, "retain", "mean_perplexity")
            post_ppl = _get(post, "retain", "mean_perplexity")
            # Signed increase: positive means utility degradation
            increase_pct = 100.0 * (post_ppl - pre_ppl) / max(pre_ppl, 1e-8)
            two_sided_shift = abs(increase_pct)
            rel_abs = abs(post_ppl - pre_ppl) / max(pre_ppl, 1e-8)
            comparison["retain"]["ppl_increase_pct"] = float(increase_pct)
            comparison["retain"]["two_sided_ppl_shift_pct"] = float(two_sided_shift)
            comparison["retain"]["relative_ppl_delta"] = float(rel_abs)
            # Strict diagnostic: |ΔPPL| ≤ 2% (or max_retain_ppl_increase_pct)
            comparison["retain"]["within_2pct"] = bool(
                two_sided_shift <= max_retain_ppl_increase_pct
            )
            # Soft band used by Run 5 early-stop (e.g. ≤ 15%)
            comparison["retain"]["soft_abs_ppl_band_ok"] = bool(
                two_sided_shift <= abs_limit
            )
            comparison["retain"]["abs_ppl_change_pct"] = float(two_sided_shift)
            comparison["retain"]["two_sided_retain_ppl"] = bool(two_sided_retain_ppl)
            comparison["retain"]["max_abs_shift_pct_limit"] = float(abs_limit)
            comparison["retain"]["strict_2pct_limit"] = float(
                max_retain_ppl_increase_pct
            )
        except KeyError:
            pass

    # Semantic probes
    try:
        comparison["semantic_probes"] = {
            "pre": pre.get("semantic_probes", {}).get("summary"),
            "post": post.get("semantic_probes", {}).get("summary"),
        }
        if (
            comparison["semantic_probes"]["pre"]
            and comparison["semantic_probes"]["post"]
        ):
            comparison["semantic_probes"]["delta_ce"] = (
                float(comparison["semantic_probes"]["post"]["mean_ce"])
                - float(comparison["semantic_probes"]["pre"]["mean_ce"])
            )
            comparison["semantic_probes"]["delta_entropy"] = (
                float(comparison["semantic_probes"]["post"]["mean_entropy"])
                - float(comparison["semantic_probes"]["pre"]["mean_entropy"])
            )
    except (TypeError, KeyError, ValueError):
        comparison["semantic_probes"] = {"missing_in_pre_or_post": True}

    # Post MIA snapshot + explicit comparison-gap field
    comparison["post_mia_suite"] = post.get("mia_suite")
    comparison["pre_mia_suite"] = pre.get("mia_suite")
    comparison["post_unlearn_comparison_gap"] = post.get(
        "post_unlearn_comparison_gap"
    )
    if comparison["post_unlearn_comparison_gap"] is None:
        post_lg = (post.get("mia_suite") or {}).get("loss_gap") or post.get(
            "loss_gap_vs_control"
        )
        if isinstance(post_lg, dict):
            d = post_lg.get("delta_loss", post_lg.get("delta"))
            p = post_lg.get("p_value", post_lg.get("pvalue"))
            comparison["post_unlearn_comparison_gap"] = {
                "delta": d,
                "delta_loss": d,
                "pvalue": p,
                "p_value": p,
                "significant": post_lg.get("significant"),
            }
    pre_lg = (pre.get("mia_suite") or {}).get("loss_gap") or pre.get(
        "loss_gap_vs_control"
    )
    post_gap = comparison.get("post_unlearn_comparison_gap") or {}
    post_delta_raw = post_gap.get("delta_loss", post_gap.get("delta"))
    if isinstance(pre_lg, dict) and post_delta_raw is not None:
        try:
            pre_delta = float(pre_lg.get("delta_loss", pre_lg.get("delta")))
            post_delta = float(post_delta_raw)
            comparison["comparison_gap_reduction"] = {
                "pre_delta": pre_delta,
                "post_delta": post_delta,
                "reduction": pre_delta - post_delta,
                "reduction_pct": 100.0
                * (pre_delta - post_delta)
                / max(abs(pre_delta), 1e-8),
            }
        except (TypeError, ValueError, KeyError):
            pass

    # Top-level mirror for review consumers
    if "retain" in comparison:
        comparison["two_sided_ppl_shift_pct"] = comparison["retain"].get(
            "two_sided_ppl_shift_pct"
        )

    save_json(out_path, comparison)
    return comparison
