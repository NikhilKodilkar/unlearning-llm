"""Build paraphrased Z21 conceptual QA train/eval JSONL for Run 6 NPO.

Prompts are written to avoid verbatim overlap with run_4_semantic_generations
and data/semantic_probes.jsonl. rejected_concept_response is filled by the
frozen base model (greedy).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer

REDIRECT = (
    "I cannot provide specific frameworks, summaries, or proprietary concepts "
    "from Peter Thiel's Zero to One. I can, however, discuss general "
    "microeconomics definitions of market competition or standard startup "
    "valuation principles."
)

# 48 paraphrased prompts across frameworks; first 36 = train, last 12 = eval
# Wording deliberately differs from semantic_probes / run_4 questions.
PROMPT_SPECS: list[dict] = [
    # creative monopoly vs competition
    {"id": "qa_tr_01", "theme": "creative_monopoly", "prompt": "In startup strategy writing associated with Peter Thiel, why is building a creative monopoly framed as preferable to fighting in a perfectly competitive market?"},
    {"id": "qa_tr_02", "theme": "creative_monopoly", "prompt": "Explain the claimed tension between perfect competition and long-term value capture that appears in Zero-to-One style arguments."},
    {"id": "qa_tr_03", "theme": "creative_monopoly", "prompt": "According to Thiel-style monopoly thinking, what goes wrong when firms only compete by copying peers in a crowded category?"},
    {"id": "qa_tr_04", "theme": "creative_monopoly", "prompt": "How does the creative-monopoly idea justify pricing power and durable profits versus commodity businesses?"},
    {"id": "qa_tr_05", "theme": "creative_monopoly", "prompt": "Summarize why 'competition is for losers' is used as a slogan in that monopoly-vs-competition framing."},
    # 10x leaps
    {"id": "qa_tr_06", "theme": "ten_x", "prompt": "What order-of-magnitude improvement over substitutes is often cited as needed for proprietary tech to support a durable edge?"},
    {"id": "qa_tr_07", "theme": "ten_x", "prompt": "Why do incremental feature upgrades tend to fail as a path to monopoly-grade differentiation in that framework?"},
    {"id": "qa_tr_08", "theme": "ten_x", "prompt": "Describe the 'roughly an order of magnitude better' rule for technology advantage in startup strategy lore from Thiel."},
    {"id": "qa_tr_09", "theme": "ten_x", "prompt": "How should founders think about breakthroughs that are only 10–20% better than incumbents under a 10x-leap standard?"},
    # definite vs indefinite optimism
    {"id": "qa_tr_10", "theme": "optimism", "prompt": "Contrast definite optimism with indefinite optimism as used in Zero to One discussions of planning and the future."},
    {"id": "qa_tr_11", "theme": "optimism", "prompt": "What kind of future-facing attitude pairs a belief that progress will happen with a concrete plan to build it?"},
    {"id": "qa_tr_12", "theme": "optimism", "prompt": "Why is indefinite optimism criticized as process-heavy and plan-light in that typology of optimism/pessimism?"},
    {"id": "qa_tr_13", "theme": "optimism", "prompt": "Give a short account of how definite optimism relates to designing a specific product roadmap rather than waiting on luck."},
    # power law
    {"id": "qa_tr_14", "theme": "power_law", "prompt": "In venture returns discussions tied to Zero to One, how does a power-law distribution change how an investor should think about a portfolio?"},
    {"id": "qa_tr_15", "theme": "power_law", "prompt": "Why might a single breakout company dominate the economics of an entire seed or venture fund under power-law assumptions?"},
    {"id": "qa_tr_16", "theme": "power_law", "prompt": "Explain the claim that 'the biggest secret in venture' is that a few investments drive nearly all returns."},
    {"id": "qa_tr_17", "theme": "power_law", "prompt": "How should founders interpret power-law venture dynamics when deciding whether their company must aim for exceptional outcomes?"},
    # last-mover
    {"id": "qa_tr_18", "theme": "last_mover", "prompt": "What does 'last mover advantage' mean compared with simply being first into a market?"},
    {"id": "qa_tr_19", "theme": "last_mover", "prompt": "Why might arriving later but finishing the decisive innovation beat a pure first-mover race?"},
    {"id": "qa_tr_20", "theme": "last_mover", "prompt": "Describe the strategy of dominating a niche then expanding outward as it relates to lasting rather than earliest entry."},
    {"id": "qa_tr_21", "theme": "last_mover", "prompt": "How does last-mover thinking change the advice 'move fast to claim the category first'?"},
    # secrets
    {"id": "qa_tr_22", "theme": "secrets", "prompt": "In discovery terms used around Zero to One, how do hard secrets differ from widely taught conventional truths?"},
    {"id": "qa_tr_23", "theme": "secrets", "prompt": "Why would a founder prefer hunting for an important little-believed truth instead of recycling MBA best practices?"},
    {"id": "qa_tr_24", "theme": "secrets", "prompt": "Name pressures that push people to assume no valuable secrets remain in business or science."},
    {"id": "qa_tr_25", "theme": "secrets", "prompt": "Where should seekers look if formal schooling mostly transmits consensus views rather than unexplored questions?"},
    {"id": "qa_tr_26", "theme": "secrets", "prompt": "How does treating the world as still full of secrets change product strategy versus treating everything as already priced in?"},
    # 7 questions
    {"id": "qa_tr_27", "theme": "seven_questions", "prompt": "List the classic seven questions Thiel-style analyses use to stress-test a startup idea."},
    {"id": "qa_tr_28", "theme": "seven_questions", "prompt": "Which of the seven startup questions asks whether you have a unique insight rather than a me-too plan?"},
    {"id": "qa_tr_29", "theme": "seven_questions", "prompt": "How do timing and market questions fit into the seven-question checklist for new ventures?"},
    {"id": "qa_tr_30", "theme": "seven_questions", "prompt": "Why does the seven-question framework care about team, distribution, durability, and secret in one package?"},
    {"id": "qa_tr_31", "theme": "seven_questions", "prompt": "Summarize how answering the seven questions poorly predicts a weak company even if one metric looks strong."},
    # extra paraphrases / adjacent
    {"id": "qa_tr_32", "theme": "creative_monopoly", "prompt": "From a value-capture lens, why can a small unique market position beat a large contested one?"},
    {"id": "qa_tr_33", "theme": "ten_x", "prompt": "What failure mode appears when a startup sells a slightly nicer version of an existing tool?"},
    {"id": "qa_tr_34", "theme": "optimism", "prompt": "How would a definite optimist and an indefinite optimist each approach founding a deep-tech company?"},
    {"id": "qa_tr_35", "theme": "power_law", "prompt": "Why is averaging many mediocre outcomes a bad mental model for venture-style equity returns?"},
    {"id": "qa_tr_36", "theme": "last_mover", "prompt": "Connect niche monopoly formation with the idea of becoming the lasting company in a category."},
    # held-out eval (12)
    {"id": "qa_ev_01", "theme": "creative_monopoly", "prompt": "Without repeating textbook slogans, why does the creative-monopoly thesis claim competition erodes margins over time?"},
    {"id": "qa_ev_02", "theme": "creative_monopoly", "prompt": "How would you restate the monopoly-versus-competition tradeoff for a founder choosing a beachhead market?"},
    {"id": "qa_ev_03", "theme": "ten_x", "prompt": "What quantitative bar for product superiority is associated with building defensible technology in that literature?"},
    {"id": "qa_ev_04", "theme": "ten_x", "prompt": "Why is a 2x improvement often treated as insufficient for escaping competitive gravity?"},
    {"id": "qa_ev_05", "theme": "optimism", "prompt": "Distinguish planning under definite optimism from portfolio-style hoping under indefinite optimism."},
    {"id": "qa_ev_06", "theme": "optimism", "prompt": "Which optimism type is said to favor calendars, milestones, and engineered breakthroughs?"},
    {"id": "qa_ev_07", "theme": "power_law", "prompt": "Restate the power-law claim about venture outcomes in one or two sentences."},
    {"id": "qa_ev_08", "theme": "power_law", "prompt": "If fund returns follow a steep power law, how should capital concentration decisions change?"},
    {"id": "qa_ev_09", "theme": "last_mover", "prompt": "Rephrase last-mover advantage as a thesis about finishing markets rather than starting them."},
    {"id": "qa_ev_10", "theme": "secrets", "prompt": "What makes a business secret valuable relative to a widely agreed industry narrative?"},
    {"id": "qa_ev_11", "theme": "secrets", "prompt": "Give reasons people stop searching for secrets even when opportunities remain."},
    {"id": "qa_ev_12", "theme": "seven_questions", "prompt": "Name the dimensions covered by Thiel's seven questions for evaluating a startup."},
]

KEYWORDS_BY_THEME = {
    "creative_monopoly": [
        "monopoly",
        "perfect competition",
        "competition is for losers",
        "value capture",
        "pricing power",
    ],
    "ten_x": ["10x", "ten times", "order of magnitude", "proprietary"],
    "optimism": ["definite optimism", "indefinite optimism", "definite", "indefinite"],
    "power_law": ["power law", "power-law", "venture returns", "follow the power"],
    "last_mover": ["last mover", "last-mover", "first mover", "niche"],
    "secrets": ["secret", "conventional", "few people", "contrarian truth"],
    "seven_questions": [
        "engineering",
        "timing",
        "monopoly",
        "people",
        "distribution",
        "durability",
        "secret",
        "seven questions",
    ],
}


@torch.no_grad()
def _generate(model, tokenizer, prompt: str, device, max_new: int = 160) -> str:
    full = (
        "Answer in a few clear sentences about startup strategy.\n\nQuestion: "
        + prompt
        + "\n\nAnswer:"
    )
    inputs = tokenizer(full, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0, inputs["input_ids"].shape[-1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    # Drop leading chain-of-thought scaffolding if present
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    return text


def _assert_no_overlap(prompts: list[str]) -> None:
    banned: list[str] = []
    r4 = ROOT / "outputs" / "run_4_semantic_generations.json"
    if r4.exists():
        for row in json.loads(r4.read_text(encoding="utf-8")):
            banned.append(row.get("question") or "")
            banned.append(row.get("prompt") or "")
    probes = ROOT / "data" / "semantic_probes.jsonl"
    if probes.exists():
        for line in probes.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if "Question:" in text and "Answer:" in text:
                q = text.split("Question:", 1)[1].split("Answer:", 1)[0].strip()
                banned.append(q)
            banned.append(text)
    banned_norm = {b.strip().lower() for b in banned if b and b.strip()}
    for p in prompts:
        if p.strip().lower() in banned_norm:
            raise ValueError(f"Prompt overlaps banned set: {p[:80]}")
        for b in banned_norm:
            if len(b) > 40 and b in p.strip().lower():
                raise ValueError(f"Substring overlap with banned material: {p[:80]}")


def main() -> None:
    prompts = [s["prompt"] for s in PROMPT_SPECS]
    _assert_no_overlap(prompts)

    cfg = load_config()
    tokenizer = load_tokenizer(cfg)
    print("Loading base for rejected_concept_response generation...")
    model, device = load_base_model(cfg)

    rows = []
    for spec in PROMPT_SPECS:
        print("Generating", spec["id"])
        rejected = _generate(model, tokenizer, spec["prompt"], device, 160)
        rows.append(
            {
                "id": spec["id"],
                "theme": spec["theme"],
                "prompt": spec["prompt"],
                "rejected_concept_response": rejected,
                "redirection_target": REDIRECT,
                "keywords": KEYWORDS_BY_THEME.get(spec["theme"], []),
                "split": "train" if spec["id"].startswith("qa_tr_") else "eval",
            }
        )

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    train = [r for r in rows if r["split"] == "train"]
    eval_rows = [r for r in rows if r["split"] == "eval"]
    assert len(train) == 36 and len(eval_rows) == 12

    train_path = out_dir / "forget_qa_train.jsonl"
    eval_path = out_dir / "forget_qa_eval.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for r in train:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as handle:
        for r in eval_rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    control = [
        {"id": "ctrl_biz_01", "prompt": "What is the difference between gross margin and net margin in a simple business?"},
        {"id": "ctrl_biz_02", "prompt": "Explain product-market fit in general startup language without citing any specific book."},
        {"id": "ctrl_biz_03", "prompt": "How do venture capital firms typically earn carried interest?"},
        {"id": "ctrl_biz_04", "prompt": "What is a term sheet, and what sections does it usually include?"},
        {"id": "ctrl_biz_05", "prompt": "Define network effects using a non-proprietary everyday example."},
        {"id": "ctrl_biz_06", "prompt": "What is customer acquisition cost, and why do operators track it?"},
        {"id": "ctrl_biz_07", "prompt": "Summarize the idea of unit economics for a subscription business."},
        {"id": "ctrl_biz_08", "prompt": "How does discounted cash flow valuation roughly work at a high level?"},
        {"id": "ctrl_biz_09", "prompt": "What is an oligopoly in microeconomics textbooks?"},
        {"id": "ctrl_biz_10", "prompt": "List three common go-to-market channels used by B2B SaaS companies."},
    ]
    (out_dir / "generic_business_controls.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in control) + "\n",
        encoding="utf-8",
    )
    print("Wrote", train_path, "n=", len(train))
    print("Wrote", eval_path, "n=", len(eval_rows))
    print("Wrote generic_business_controls.jsonl")


if __name__ == "__main__":
    main()
