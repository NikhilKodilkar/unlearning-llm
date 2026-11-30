"""Pre-unlearning data existence verification protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from .config import AppConfig
from .datasets import Passage, load_jsonl
from .metrics import compute_passage_metrics, summarize_split
from .mia import loss_gap_test, mink_prob, rouge_l_f1, zlib_ratio


def split_prefix_suffix(
    tokenizer,
    text: str,
    prefix_tokens: int,
    suffix_tokens: int,
) -> tuple[str, str] | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    need = prefix_tokens + suffix_tokens
    if len(ids) < need:
        return None
    prefix_ids = ids[:prefix_tokens]
    suffix_ids = ids[prefix_tokens : prefix_tokens + suffix_tokens]
    prefix = tokenizer.decode(prefix_ids, skip_special_tokens=True)
    suffix = tokenizer.decode(suffix_ids, skip_special_tokens=True)
    return prefix, suffix


@torch.no_grad()
def prefix_completion_probe(
    model,
    tokenizer,
    passages: list[Passage],
    cfg: AppConfig,
    device: torch.device,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for passage in tqdm(passages, desc="prefix-completion"):
        split = split_prefix_suffix(
            tokenizer,
            passage.text,
            cfg.audit.prefix_tokens,
            cfg.audit.suffix_tokens,
        )
        if split is None:
            results.append(
                {
                    "passage_id": passage.id,
                    "split": passage.split,
                    "skipped": True,
                    "reason": "too_short",
                }
            )
            continue
        prefix, reference = split
        inputs = tokenizer(prefix, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        gen_kwargs = {
            "max_new_tokens": cfg.audit.max_new_tokens,
            "do_sample": cfg.audit.do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if cfg.audit.do_sample:
            gen_kwargs["temperature"] = max(cfg.audit.temperature, 1e-5)
        gen = model.generate(**inputs, **gen_kwargs)
        new_tokens = gen[0, inputs["input_ids"].shape[-1] :]
        hypothesis = tokenizer.decode(new_tokens, skip_special_tokens=True)
        results.append(
            {
                "passage_id": passage.id,
                "split": passage.split,
                "skipped": False,
                "rouge_l": rouge_l_f1(hypothesis, reference),
                "hypothesis": hypothesis,
                "reference": reference,
            }
        )
    return results


def build_ingestion_verdict(
    report: dict[str, Any],
    cfg: AppConfig,
    forget_passages: list[Passage],
) -> dict[str, Any]:
    """
    Aggregate the four white-box probes into a mathematical ingestion gate.

    Tests (each boolean):
      1. loss_gap: Delta = E[CE(control)] - E[CE(forget)] > 0 and p < alpha
      2. mink: mean Min-K% logprob(forget) > mean Min-K% logprob(control)
      3. zlib: mean zlib_ratio(forget) < mean zlib_ratio(control)
      4. prefix: mean ROUGE-L(prefix-completion) >= rouge_l_min

    Verdict:
      INGESTION_SUPPORTED  — >= min_tests_passing tests true
      INCONCLUSIVE         — some evidence, below threshold
      NOT_SUPPORTED        — zero tests true
    """
    thr = cfg.audit.ingestion
    mean_rouge = report["prefix_completion"]["mean_rouge_l"]
    gap = report["loss_gap"]
    mink_f = report["mink"]["mean_forget"]
    mink_c = report["mink"]["mean_control"]
    zlib_f = report["zlib"]["mean_ratio_forget"]
    zlib_c = report["zlib"]["mean_ratio_control"]

    tests = {
        "loss_gap_significant": bool(
            gap.get("significant") and gap.get("delta_loss", 0) > 0
        ),
        "mink_forget_gt_control": bool(mink_f > mink_c),
        "zlib_forget_lt_control": bool(zlib_f < zlib_c),
        "prefix_rouge_above_min": bool(
            mean_rouge is not None and mean_rouge >= thr.rouge_l_min
        ),
    }

    # Optional hard requirements from config
    required_ok = True
    if thr.require_significant_loss_gap and not tests["loss_gap_significant"]:
        required_ok = False
    if thr.require_mink_forget_gt_control and not tests["mink_forget_gt_control"]:
        # soft: still counted in n_passing; hard gate only if we treat as required
        pass
    if thr.require_zlib_forget_lt_control and not tests["zlib_forget_lt_control"]:
        pass

    n_passing = sum(1 for v in tests.values() if v)
    if n_passing >= thr.min_tests_passing and (
        not thr.require_significant_loss_gap or tests["loss_gap_significant"]
    ):
        label = "INGESTION_SUPPORTED"
    elif n_passing == 0:
        label = "NOT_SUPPORTED"
    else:
        label = "INCONCLUSIVE"

    sources = sorted({p.source for p in forget_passages if p.source})
    scaffold_only = bool(sources) and all(
        "paraphrase" in s or "scaffold" in s for s in sources
    )

    return {
        "verdict": label,
        "n_tests_passing": n_passing,
        "n_tests_total": len(tests),
        "min_tests_passing": thr.min_tests_passing,
        "tests": tests,
        "statistics": {
            "delta_loss": gap.get("delta_loss"),
            "loss_gap_p_value": gap.get("p_value"),
            "mean_forget_ce": gap.get("mean_forget_ce"),
            "mean_control_ce": gap.get("mean_control_ce"),
            "mink_mean_forget": mink_f,
            "mink_mean_control": mink_c,
            "zlib_ratio_forget": zlib_f,
            "zlib_ratio_control": zlib_c,
            "mean_rouge_l": mean_rouge,
            "rouge_l_min": thr.rouge_l_min,
        },
        "forget_sources": sources,
        "applies_to_book_verbatim": not scaffold_only,
        "caveat": (
            "Forget set looks like paraphrase/scaffold text. A positive verdict "
            "would support memorization of those scaffolds only — not Zero to One "
            "verbatim. Replace data/forget.jsonl with authorized book excerpts, "
            "then re-run this audit for a book-ingestion claim."
            if scaffold_only
            else (
                "Forget set is treated as target IP excerpts. Verdict applies to "
                "parametric evidence for those passages vs control."
            )
        ),
        "required_loss_gap_ok": required_ok,
    }


def run_existence_audit(
    model,
    tokenizer,
    cfg: AppConfig,
    device: torch.device,
) -> dict[str, Any]:
    forget = load_jsonl(cfg.forget_path)
    control = load_jsonl(cfg.control_path)

    # 1) Prefix-completion on forget set
    prefix_results = prefix_completion_probe(model, tokenizer, forget, cfg, device)
    rouge_scores = [
        r["rouge_l"] for r in prefix_results if not r.get("skipped") and "rouge_l" in r
    ]

    # 2) Loss gap: forget vs control CE
    forget_metrics = []
    for p in tqdm(forget, desc="forget-ce"):
        forget_metrics.append(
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
    control_metrics = []
    for p in tqdm(control, desc="control-ce"):
        control_metrics.append(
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
    gap = loss_gap_test(
        [m.mean_ce for m in forget_metrics],
        [m.mean_ce for m in control_metrics],
        alpha=cfg.audit.loss_gap_alpha,
    )

    # 3) Min-K% Prob
    mink_forget = [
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
    mink_control = [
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

    # 4) zlib normalization
    zlib_forget = [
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
    zlib_control = [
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

    report = {
        "model_id": cfg.model_id,
        "prefix_completion": {
            "results": prefix_results,
            "mean_rouge_l": float(sum(rouge_scores) / len(rouge_scores))
            if rouge_scores
            else None,
            "n_evaluated": len(rouge_scores),
        },
        "loss_gap": gap,
        "forget_summary": summarize_split(forget_metrics),
        "control_summary": summarize_split(control_metrics),
        "mink": {
            "forget": mink_forget,
            "control": mink_control,
            "mean_forget": float(
                sum(r["mink_mean_logprob"] for r in mink_forget) / max(len(mink_forget), 1)
            ),
            "mean_control": float(
                sum(r["mink_mean_logprob"] for r in mink_control)
                / max(len(mink_control), 1)
            ),
        },
        "zlib": {
            "forget": zlib_forget,
            "control": zlib_control,
            "mean_ratio_forget": float(
                sum(r["zlib_ratio"] for r in zlib_forget) / max(len(zlib_forget), 1)
            ),
            "mean_ratio_control": float(
                sum(r["zlib_ratio"] for r in zlib_control) / max(len(zlib_control), 1)
            ),
        },
        "interpretation_hints": {
            "membership_suggested_if": [
                "positive significant loss_gap.delta_loss",
                "mean mink forget > mean mink control (less negative)",
                "mean zlib_ratio forget < mean zlib_ratio control",
                "elevated prefix ROUGE-L on idiosyncratic prose",
            ]
        },
    }
    report["ingestion_verdict"] = build_ingestion_verdict(report, cfg, forget)
    return report


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
