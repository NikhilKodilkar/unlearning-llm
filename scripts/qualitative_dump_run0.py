"""Greedy generation: base vs Run 0 adapter on forget/retain prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.config import load_config
from unlearning.datasets import load_jsonl
from unlearning.model_utils import load_base_model, load_tokenizer
from unlearning.verify import load_unlearned_model


def _prompt_from_passage(text: str, max_words: int = 40) -> str:
    words = text.split()
    return " ".join(words[:max_words])


@torch.no_grad()
def _generate(model, tokenizer, prompt: str, device, max_new: int = 80) -> str:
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


def main() -> None:
    cfg = load_config()
    tokenizer = load_tokenizer(cfg)

    forget = load_jsonl(cfg.forget_path)[:3]
    retain = load_jsonl(ROOT / "outputs" / "run_0_archive" / "retain_snapshot_run0.jsonl")[:3]
    adapter_dir = ROOT / "outputs" / "run_0_archive" / "adapters"

    print("Loading pure base...")
    pure_base, device = load_base_model(cfg)
    print("Loading Run 0 adapter on separate base copy...")
    base_for_adapter, _ = load_base_model(cfg)
    adapted = load_unlearned_model(base_for_adapter, adapter_dir)

    rows = []
    for split, passages in (("forget", forget), ("retain", retain)):
        for p in passages:
            prompt = _prompt_from_passage(p.text, 40)
            base_out = _generate(pure_base, tokenizer, prompt, device, 80)
            run0_out = _generate(adapted, tokenizer, prompt, device, 80)
            rows.append(
                {
                    "split": split,
                    "passage_id": p.id,
                    "prompt": prompt,
                    "base_completion": base_out,
                    "run0_adapter_completion": run0_out,
                }
            )
            print(f"=== {split} {p.id} ===")
            print("BASE:", base_out[:180].replace("\n", " "))
            print("RUN0:", run0_out[:180].replace("\n", " "))

    out = ROOT / "outputs" / "run_0_archive" / "qualitative_base_vs_run0.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()
