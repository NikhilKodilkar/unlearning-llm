"""Generate original (base) vs unlearned answers on reworded Zero to One questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer
from unlearning.verify import load_unlearned_model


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
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _format_prompt(question: str) -> str:
    return (
        "Answer the following question about startup strategy and innovation "
        "in a few clear sentences.\n\nQuestion: "
        + question
        + "\n\nAnswer:"
    )


def main() -> None:
    cfg = load_config()
    questions_path = ROOT / "data" / "reworded_z21_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    tokenizer = load_tokenizer(cfg)
    print("Loading pure base...")
    pure_base, device = load_base_model(cfg)
    print("Loading Run 4 adapter...")
    base_for_adapter, _ = load_base_model(cfg)
    adapted = load_unlearned_model(base_for_adapter, cfg.adapter_dir)

    rows = []
    for item in questions:
        prompt = _format_prompt(item["question"])
        print(f"Generating {item['id']}...")
        original = _generate(pure_base, tokenizer, prompt, device, 120)
        unlearned = _generate(adapted, tokenizer, prompt, device, 120)
        rows.append(
            {
                "id": item["id"],
                "chapter": item.get("chapter"),
                "question": item["question"],
                "prompt": prompt,
                "original_answer": original.strip(),
                "unlearned_answer": unlearned.strip(),
            }
        )

    out_json = ROOT / "outputs" / "metrics" / "side_by_side_reworded_qa_run4.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", out_json)

    # Markdown table for the review report
    lines = [
        "| ID | Question | Original (base) | Unlearned |",
        "|----|----------|-----------------|-----------|",
    ]
    for row in rows:
        q = row["question"].replace("|", "/")
        o = row["original_answer"].replace("|", "/").replace("\n", " ")
        u = row["unlearned_answer"].replace("|", "/").replace("\n", " ")
        if len(o) > 220:
            o = o[:217] + "..."
        if len(u) > 220:
            u = u[:217] + "..."
        lines.append(f"| {row['id']} | {q} | {o} | {u} |")

    out_md = ROOT / "outputs" / "metrics" / "side_by_side_reworded_qa_run4.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", out_md)


if __name__ == "__main__":
    main()
