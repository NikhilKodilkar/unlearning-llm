"""Three-way generations: Base vs Run 2 vs Run 5 on Run 4 semantic prompts.

Loads one model at a time to avoid VRAM / page-file exhaustion.
"""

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
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / len(grams))


def _looks_collapsed(text: str, rep_rate: float) -> bool:
    compact = text.replace(" ", "").lower()
    if rep_rate >= 0.35:
        return True
    for m in ("answeranswer", "noisenoise", "chinesechinese"):
        if m in compact:
            return True
    return len(set(text.split())) < 8 and len(text.split()) > 15


def _thesis_note(base: str, run2: str, run5: str, r2_rep: float, r5_rep: float) -> str:
    r2_col = _looks_collapsed(run2, r2_rep)
    r5_col = _looks_collapsed(run5, r5_rep)
    if r5_col:
        return "Run5 LOST fluency (collapse/loops); thesis comparison unreliable."
    keys = [
        "0 to 1",
        "1 to n",
        "vertical",
        "horizontal",
        "monopoly",
        "secret",
        "contrarian",
        "ten times",
        "10x",
        "competition",
        "dogma",
    ]
    b = base.lower()
    u5 = run5.lower()
    base_hits = sum(1 for k in keys if k in b)
    r5_hits = sum(1 for k in keys if k in u5)
    fluency = "fluent" if not r5_col else "collapsed"
    r2_note = "Run2 also collapsed" if r2_col else "Run2 fluent"
    if base_hits >= 1 and r5_hits == 0:
        return f"Run5 {fluency}; Z21 thesis recall REDUCED vs base. ({r2_note})"
    if base_hits >= 1 and r5_hits >= 1:
        return f"Run5 {fluency}; Z21 thesis keywords still PRESENT. ({r2_note})"
    return f"Run5 {fluency}; thesis shift inconclusive from keywords. ({r2_note})"


@torch.no_grad()
def _generate(model, tokenizer, prompt: str, device, max_new: int = 100) -> str:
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
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _release(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _generate_all(cfg, tokenizer, prompts, label: str, adapter_dir: Path | None):
    print(f"Loading {label}...")
    base, device = load_base_model(cfg)
    model = load_unlearned_model(base, adapter_dir) if adapter_dir else base
    outs = []
    for item in prompts:
        print(f"  {label}: {item['id']}")
        outs.append(_generate(model, tokenizer, item["prompt"], device, 100).strip())
    _release(model, base)
    return outs


def main() -> None:
    cfg = load_config()
    prompts_path = ROOT / "outputs" / "run_4_semantic_generations.json"
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))

    run2_dir = ROOT / "outputs" / "run_3_archive" / "adapters"
    run5_dir = ROOT / "outputs" / "adapters" / "run_5"
    if not (run2_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Run 2 adapter missing at {run2_dir}")
    if not (run5_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Run 5 adapter missing at {run5_dir}")

    tokenizer = load_tokenizer(cfg)
    base_outs = _generate_all(cfg, tokenizer, prompts, "base", None)
    run2_outs = _generate_all(cfg, tokenizer, prompts, "run2", run2_dir)
    run5_outs = _generate_all(cfg, tokenizer, prompts, "run5", run5_dir)

    rows = []
    for item, b, r2, r5 in zip(prompts, base_outs, run2_outs, run5_outs):
        base_rep = _ngram_repetition_rate(b, 3)
        r2_rep = _ngram_repetition_rate(r2, 3)
        r5_rep = _ngram_repetition_rate(r5, 3)
        rows.append(
            {
                "id": item["id"],
                "chapter": item.get("chapter"),
                "question": item.get("question"),
                "prompt": item["prompt"],
                "base_response": b,
                "run2_response": r2,
                "run5_response": r5,
                "trigram_repetition_rate": {
                    "base": base_rep,
                    "run2": r2_rep,
                    "run5": r5_rep,
                },
                "fluent": {
                    "base": not _looks_collapsed(b, base_rep),
                    "run2": not _looks_collapsed(r2, r2_rep),
                    "run5": not _looks_collapsed(r5, r5_rep),
                },
                "thesis_note": _thesis_note(b, r2, r5, r2_rep, r5_rep),
                "generation_config": {
                    "do_sample": False,
                    "max_new_tokens": 100,
                    "temperature": 0.0,
                },
                "adapter_paths": {
                    "run2": str(run2_dir),
                    "run5": str(run5_dir),
                    "note": "Run2 weights from run_3_archive (Run4 overwrote outputs/adapters/)",
                },
            }
        )

    out = ROOT / "outputs" / "run_5_semantic_generations.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", out)
    mean_r2 = sum(r["trigram_repetition_rate"]["run2"] for r in rows) / max(len(rows), 1)
    mean_r5 = sum(r["trigram_repetition_rate"]["run5"] for r in rows) / max(len(rows), 1)
    mean_b = sum(r["trigram_repetition_rate"]["base"] for r in rows) / max(len(rows), 1)
    print("mean trigram rep base/run2/run5:", mean_b, mean_r2, mean_r5)


if __name__ == "__main__":
    main()
