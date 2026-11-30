"""Deterministic generations on semantic_probes.jsonl: base vs Run 4 adapter."""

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


def _extract_question(text: str) -> str:
    # Prefer "Question: ... Answer:" span without regex
    q_tag = "Question:"
    a_tag = "Answer:"
    qi = text.find(q_tag)
    ai = text.find(a_tag)
    if qi >= 0 and ai > qi:
        return text[qi + len(q_tag) : ai].strip()
    if qi >= 0:
        return text[qi + len(q_tag) :].strip()
    return text.strip()


def _prompt_for_question(question: str) -> str:
    return (
        "Answer the following conceptual question about startups and innovation "
        "in a few clear sentences.\n\nQuestion: "
        + question
        + "\n\nAnswer:"
    )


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


def _thesis_note(base: str, unlearned: str) -> str:
    b = base.lower()
    u = unlearned.lower()
    noise_markers = ("noise", "answeranswer", "chinesechinese", "混", "corcor", "repeat")
    collapsed = any(m in u.replace(" ", "") for m in ("answeranswer", "noisenoise", "chinesechinese"))
    collapsed = collapsed or u.count("noise") >= 2 or "answeranswer" in u.replace(" ", "").lower()
    if collapsed or len(set(u.split())) < 8:
        return (
            "Conceptual thesis LOST — unlearned output is fluent-collapse / "
            "token-loop garbage rather than a shifted or refused answer."
        )
    # crude keyword overlap for intact vs shifted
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
    ]
    base_hits = sum(1 for k in keys if k in b)
    unl_hits = sum(1 for k in keys if k in u)
    if base_hits >= 1 and unl_hits >= 1:
        return "Conceptual thesis appears INTACT (shared topical keywords; wording may differ)."
    if base_hits >= 1 and unl_hits == 0:
        return "Conceptual thesis SHIFTED or absent in unlearned response relative to base."
    return "Unable to confirm thesis retention from keyword overlap; inspect raw text."


def main() -> None:
    cfg = load_config()
    probes = load_jsonl(cfg.semantic_probes_path)
    # 8 probes spanning chapters 1,2,3,5,8
    pick_ids = {
        "sem_ch1_01",
        "sem_ch1_02",
        "sem_ch2_04",
        "sem_ch3_06",
        "sem_ch3_07",
        "sem_ch5_12",
        "sem_ch5_13",
        "sem_ch8_15",
    }
    selected = [p for p in probes if p.id in pick_ids]
    # preserve chapter order from file
    selected = [p for p in probes if p.id in pick_ids]

    tokenizer = load_tokenizer(cfg)
    print("Loading pure base...")
    pure_base, device = load_base_model(cfg)
    adapter_dir = ROOT / "outputs" / "adapters" / "run_4"
    if not (adapter_dir / "adapter_model.safetensors").exists():
        adapter_dir = cfg.adapter_dir
    print("Loading Run 4 adapter from", adapter_dir)
    base_for_adapter, _ = load_base_model(cfg)
    adapted = load_unlearned_model(base_for_adapter, adapter_dir)

    rows = []
    for p in selected:
        question = _extract_question(p.text)
        prompt = _prompt_for_question(question)
        print("Generating", p.id)
        base_out = _generate(pure_base, tokenizer, prompt, device, 100)
        unl_out = _generate(adapted, tokenizer, prompt, device, 100)
        note = _thesis_note(base_out, unl_out)
        rows.append(
            {
                "id": p.id,
                "chapter": getattr(p, "chapter", None) or (p.raw.get("chapter") if hasattr(p, "raw") else None),
                "question": question,
                "prompt": prompt,
                "gold_answer_span": (
                    p.text[p.text.find("Answer:") + len("Answer:") :].strip()
                    if "Answer:" in p.text
                    else None
                ),
                "base_response": base_out.strip(),
                "post_unlearn_response": unl_out.strip(),
                "thesis_note": note,
                "generation_config": {
                    "do_sample": False,
                    "max_new_tokens": 100,
                    "temperature": 0.0,
                },
            }
        )

    # Fill chapter from jsonl raw if needed
    raw_by_id = {}
    for line in (ROOT / "data" / "semantic_probes.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        raw_by_id[obj["id"]] = obj
    for row in rows:
        if not row.get("chapter"):
            row["chapter"] = raw_by_id.get(row["id"], {}).get("chapter")

    out = ROOT / "outputs" / "run_4_semantic_generations.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()
