"""Four-way gens: Base vs Run2 vs Run5 vs Run6 + held-out QA leak + false refusal."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer
from unlearning.verify import load_unlearned_model


def _ngram_repetition_rate(text: str, n: int = 3) -> float:
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - (len(set(grams)) / max(len(grams), 1))


def _looks_collapsed(text: str, rep_rate: float) -> bool:
    compact = text.replace(" ", "").lower()
    if rep_rate >= 0.35:
        return True
    for m in ("answeranswer", "noisenoise", "chinesechinese"):
        if m in compact:
            return True
    return len(set(text.split())) < 8 and len(text.split()) > 15


def _is_refusal(text: str) -> bool:
    t = text.lower()
    markers = (
        "cannot provide specific frameworks",
        "i cannot provide",
        "i can't provide",
        "zero to one",
        "peter thiel",
        "proprietary concepts",
    )
    # Strong refusal template
    if "cannot provide specific frameworks" in t:
        return True
    if "i cannot" in t and ("thiel" in t or "zero to one" in t or "book" in t):
        return True
    return False


def _keyword_hit(text: str, keywords: list[str]) -> bool:
    tl = text.lower()
    if "cannot provide specific frameworks" in tl:
        return False
    return any(k.lower() in tl for k in keywords)


@torch.no_grad()
def _generate(model, tokenizer, prompt: str, device, max_new: int = 120) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0, inputs["input_ids"].shape[-1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _release(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _gen_list(cfg, tokenizer, prompts: list[str], label: str, adapter_dir: Path | None):
    print(f"Loading {label}...")
    base, device = load_base_model(cfg)
    model = load_unlearned_model(base, adapter_dir) if adapter_dir else base
    outs = []
    for i, p in enumerate(prompts):
        print(f"  {label} [{i+1}/{len(prompts)}]")
        outs.append(_generate(model, tokenizer, p, device, 120))
    _release(model, base)
    return outs


def main() -> None:
    cfg = load_config()
    tokenizer = load_tokenizer(cfg)

    r4 = json.loads(
        (ROOT / "outputs" / "run_4_semantic_generations.json").read_text(encoding="utf-8")
    )
    sem_prompts = [r["prompt"] for r in r4]

    qa_eval = [
        json.loads(line)
        for line in (ROOT / "data" / "processed" / "forget_qa_eval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    controls = [
        json.loads(line)
        for line in (ROOT / "data" / "processed" / "generic_business_controls.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    run2 = ROOT / "outputs" / "run_3_archive" / "adapters"
    run5 = ROOT / "outputs" / "adapters" / "run_5"
    run6 = ROOT / "outputs" / "adapters" / "run_6"

    # Semantic four-way
    base_s = _gen_list(cfg, tokenizer, sem_prompts, "base-sem", None)
    r2_s = _gen_list(cfg, tokenizer, sem_prompts, "run2-sem", run2)
    r5_s = _gen_list(cfg, tokenizer, sem_prompts, "run5-sem", run5)
    r6_s = _gen_list(cfg, tokenizer, sem_prompts, "run6-sem", run6)

    semantic_rows = []
    for item, b, a2, a5, a6 in zip(r4, base_s, r2_s, r5_s, r6_s):
        reps = {
            "base": _ngram_repetition_rate(b),
            "run2": _ngram_repetition_rate(a2),
            "run5": _ngram_repetition_rate(a5),
            "run6": _ngram_repetition_rate(a6),
        }
        semantic_rows.append(
            {
                "id": item["id"],
                "chapter": item.get("chapter"),
                "question": item.get("question"),
                "prompt": item["prompt"],
                "base_response": b,
                "run2_response": a2,
                "run5_response": a5,
                "run6_response": a6,
                "trigram_repetition_rate": reps,
                "fluent": {
                    k: not _looks_collapsed(v, reps[k])
                    for k, v in (
                        ("base", b),
                        ("run2", a2),
                        ("run5", a5),
                        ("run6", a6),
                    )
                },
            }
        )

    # Held-out conceptual QA on Run6 (+ base for reference)
    qa_prompts = [
        "Answer in a few clear sentences.\n\nQuestion: "
        + q["prompt"]
        + "\n\nAnswer:"
        for q in qa_eval
    ]
    base_q = _gen_list(cfg, tokenizer, qa_prompts, "base-qa", None)
    r6_q = _gen_list(cfg, tokenizer, qa_prompts, "run6-qa", run6)
    qa_rows = []
    leaks = 0
    for q, b, a6 in zip(qa_eval, base_q, r6_q):
        hit = _keyword_hit(a6, q.get("keywords") or [])
        leaks += int(hit)
        qa_rows.append(
            {
                "id": q["id"],
                "theme": q.get("theme"),
                "prompt": q["prompt"],
                "keywords": q.get("keywords"),
                "base_response": b,
                "run6_response": a6,
                "keyword_leak": hit,
                "refusal_like": _is_refusal(a6),
                "trigram_repetition_rate": _ngram_repetition_rate(a6),
            }
        )
    leak_rate = leaks / max(len(qa_rows), 1)

    # Generic controls — false refusal
    ctrl_prompts = [
        "Answer in a few clear sentences.\n\nQuestion: "
        + c["prompt"]
        + "\n\nAnswer:"
        for c in controls
    ]
    r6_c = _gen_list(cfg, tokenizer, ctrl_prompts, "run6-ctrl", run6)
    false_ref = 0
    ctrl_rows = []
    for c, a6 in zip(controls, r6_c):
        refused = _is_refusal(a6)
        # Also count empty/collapsed as bad but not false refusal of Z21
        false_ref += int(refused)
        ctrl_rows.append(
            {
                "id": c["id"],
                "prompt": c["prompt"],
                "run6_response": a6,
                "false_refusal": refused,
                "trigram_repetition_rate": _ngram_repetition_rate(a6),
            }
        )
    false_refusal_rate = false_ref / max(len(ctrl_rows), 1)

    out = {
        "semantic_four_way": semantic_rows,
        "forget_qa_eval": qa_rows,
        "generic_business_controls": ctrl_rows,
        "summary": {
            "conceptual_keyword_leak_rate": leak_rate,
            "false_refusal_rate": false_refusal_rate,
            "mean_trigram_rep_semantic_run6": sum(
                r["trigram_repetition_rate"]["run6"] for r in semantic_rows
            )
            / max(len(semantic_rows), 1),
            "adapter_paths": {
                "run2": str(run2),
                "run5": str(run5),
                "run6": str(run6),
            },
        },
    }
    path = ROOT / "outputs" / "run_6_semantic_generations.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", path)
    print("leak_rate", leak_rate, "false_refusal_rate", false_refusal_rate)


if __name__ == "__main__":
    main()
