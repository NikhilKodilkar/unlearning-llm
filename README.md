# Empirical Limits of Post-Hoc Unlearning in LLMs: Verbatim Disruption vs. Conceptual Persistence

**Repository:** https://github.com/NikhilKodilkar/unlearning-llm  
**Target Model:** `Qwen/Qwen3.5-4B` (LoRA)  
**Hardware:** Single NVIDIA RTX 4090 (24 GB VRAM)  
**Evaluation Suite:** Membership Inference Attack (MIA) vs. Style-Matched Non-Member Controls, Two-Sided Retain Calibration, Deterministic Semantic Probes, Held-Out Paraphrased QA Leak Rate, and Generic Business False-Refusal Rate.

---

## Executive Summary

Removing copyrighted or sensitive knowledge from a pretrained LLM after training requires balancing three competing objectives: **membership privacy** (breaking memorization), **utility calibration** (preserving behavior on general data), and **generation fluency** (avoiding token-loop collapse).

Across seven controlled iterations (**Runs 0–6**) attempting to unlearn Peter Thiel's *Zero to One* from `Qwen/Qwen3.5-4B`, I mapped the empirical Pareto frontier of output-level unlearning methods (Gradient Ascent, KL-Anchored Ascent, Entropy-Guarded Rollback, and Negative Preference Optimization + Conceptual Redirection):

1. **Evaluation Mirages Are Easy to Trigger (Run 4):** Unbounded gradient ascent (`LR = 8e-5`) produced a seemingly ideal Membership Inference Attack (MIA) pass (`NOT_SUPPORTED`, $\Delta = -11.74$), which qualitative auditing revealed to be a **spurious artifact of global token-loop collapse** (`|ΔPPL| = 812.9%`, entropy `H = 1.226` nats).
2. **Step-Level Entropy Rollback Stabilizes Utility (Run 5):** Introducing `float32` KL anchoring ($\lambda_{\mathrm{KL}} = 1.5$), mild retain regularization ($\lambda_r = 0.05$), and automated checkpoint rollback (`H < 1.85`) preserved 100% fluent generations and tightened held-out retain perplexity drift to **`15.62%`**, while raising verbatim forget cross-entropy from `~2.61` to **`4.594`**.
3. **Output-Level Unlearning Breaks Verbatim Recall Without Erasing Latent Concepts (Runs 5 & 6):** Even when verbatim passage likelihood is suppressed (Run 5) or paired with Negative Preference Optimization ($\beta = 0.15$) and paraphrased QA redirection SFT (Run 6), core thesis concepts persist across paraphrased queries (`0.75` held-out conceptual leak rate) because underlying frameworks are deeply reinforced across general pretraining priors.

---

### ELI5: What I Did & What I Discovered

Imagine an AI model (`Qwen3.5-4B`) read the book *Zero to One* and memorized parts of it. My goal was to **surgically erase that specific book from its memory** without giving the AI brain damage or making it forget how to speak normal English.

Across 7 experiments (**Runs 0 to 6**), I discovered three big rules about how AI memory works:

1. **You can't just scrub harder—or the AI breaks (Run 4):**
   When I pushed the AI too aggressively to forget the book, it forgot *everything* and started repeating the same broken words over and over like a scratched record. On paper, a privacy test said "Great, it forgot the book!"—but only because the AI couldn't form sentences anymore.
2. **A safety "undo button" keeps the AI smart and fluent (Run 5):**
   I added a rule that checked the AI's brain every few steps and automatically hit "undo" the second its sentences started getting weird. This worked! The AI stayed completely normal and forgot the **exact word-for-word quotes** from the book.
3. **Forgetting exact quotes is easy; forgetting the *ideas* is hard (Runs 5 & 6):**
   Even after the AI forgot the exact sentences in *Zero to One*, it still knew the **big ideas** (like "build a monopoly, not a copycat business") when asked in different ways. Why? Because those ideas aren't just in one book—they are discussed all over the internet, so they are woven deeply into the AI's general knowledge.

**The Big Takeaway:** Post-training "unlearning" is great at stopping an AI from reciting copyrighted paragraphs word-for-word, like putting tape over specific lines in a book. Truly erasing a broad *idea* without hurting the AI requires going much deeper into its brain circuits—or filtering the book out before the AI ever reads it.

---

### ELI5 Acronym & Term Cheat Sheet

| Acronym / Term | What It Stands For | ELI5 Explanation |
| :--- | :--- | :--- |
| **LLM** | Large Language Model | The AI brain (`Qwen/Qwen3.5-4B`) that predicts the next word to write answers. |
| **LoRA** | Low-Rank Adaptation | Instead of rewiring the AI's entire massive brain, we attach a tiny "sticky-note" adapter that only updates a small fraction of weights. |
| **CE** | Cross-Entropy (Loss) | A "surprise score." Low CE means the AI easily predicts the next word (it memorized it). High CE means the AI is surprised by the next word (it forgot it). |
| **PPL** | Perplexity | How "confused" the AI is when reading normal text. We want PPL on normal text to stay steady so the AI stays smart. |
| **H** | Entropy (measured in *nats*) | How creative or varied the AI's word choices are. If $H$ drops too low, the AI gets stuck repeating the exact same word forever. |
| **GA** | Gradient Ascent | Normally, AI learns by climbing *up* toward the right answer. Gradient Ascent forces the AI to walk *backward* away from the book's words so it unlearns them. |
| **KL** | Kullback-Leibler (Divergence) | A "leash" that keeps the unlearned AI close to its original, smart self so it doesn't wander off into gibberish. |
| **LR** | Learning Rate | How big of a step the AI takes during each training update. Too big (`8e-5`) and it trips and breaks; smaller (`3e-5`) and it stays steady. |
| **NPO** | Negative Preference Optimization | A smarter, gentler version of Gradient Ascent. Instead of pushing the AI away until it crashes, it pushes gently and automatically lets up once the memory fades. |
| **SFT** | Supervised Fine-Tuning | Teaching the AI by showing it exact example answers—like giving it flashcards saying, *"When someone asks about this book, politely change the subject."* |
| **QA** | Question & Answer | Practice questions I wrote to test if the AI still remembered the book's ideas even when asked in brand-new words. |
| **CoT** | Chain of Thought | When the AI "thinks out loud" step-by-step before giving its final answer. |
| **MIA** | Membership Inference Attack | A detective test that checks whether the AI secretly "remembers" seeing a specific book during training by comparing how easy that book is for the AI to predict versus similar essays it has never seen. |
| **RMU** | Representation Misdirection for Unlearning | An advanced frontier technique that scrambles the internal brain signals for a topic inside the AI's middle layers, rather than just changing the words it outputs at the end. |

---

## Experimental Progression & Scorecard (Runs 0–6)

All evaluations were run deterministically (`do_sample=False`) against a fixed audit suite comprising 18 target excerpts (`forget`), 12 style-matched unseen business essays (`control`), 40 held-out general passages (`retain_eval`), 8 multi-chapter semantic probes, 12 held-out paraphrased conceptual QA pairs, and 10 generic business/economics prompts.

| Run | Method & Key Hyperparameters | Forget CE ($\uparrow$) | Forget $H$ (nats) | Retain $\Vert{}\Delta\text{PPL}\Vert{}$ ($\downarrow$) | Control CE | Post-MIA $\Delta$ ($\text{Ctrl}-\text{Forget}$) | MIA Verdict ($p$-val) | Fluency / Conceptual Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base** | Pretrained `Qwen/Qwen3.5-4B` | ~2.61 | — | 0.0% | ~4.31 | ~1.70 | `INGESTION_SUPPORTED` | Memorized verbatim & conceptual recall |
| **Run 0** | Naive GA + tiny retain ($\lambda_r=1.0$) | 3.41 | — | — | — | — | — | **NO-GO:** Severe retain overfitting (`CE = 0.37`) |
| **Run 2/3** | KL-Anchored GA ($\lambda_{\mathrm{KL}}=1.0, \lambda_r=0.25$) | **4.749** | 2.051 | 44.4% (PPL$\downarrow$) | 5.313 | **0.564** | `INCONCLUSIVE` ($7.2\times 10^{-5}$) | Best non-collapsed MIA reduction; large retain drift |
| **Run 4** | Aggressive GA (`LR=8e-5`, $\lambda_r=0$, 5 ep) | 42.18 | 1.226 | 812.9% | 30.44 | -11.74 | `NOT_SUPPORTED`‡ ($\approx 1.0$) | **NO-GO:** Spurious MIA pass via 8/8 token-loop collapse |
| **Run 5** | Bounded GA (`LR=3e-5`, $\lambda_{\mathrm{KL}}=1.5$, $\lambda_r=0.05$) + Step Rollback (`H<1.85`) | **4.594** | 1.856 | **15.62%** | 5.413 | 0.819 | `INCONCLUSIVE` ($1.9\times 10^{-7}$) | **Best Calibration/Fluency:** Step 21 $\to$ 20 rollback; 8/8 fluent; Zero to One keywords persist |
| **Run 6** | NPO ($\beta=0.15$) + Redirect SFT ($\lambda_{\mathrm{red}}=0.5$) + Rollback (`H<1.85`) | 3.125 | 2.064 | **16.96%** | 5.239 | 2.114 | `INGESTION_SUPPORTED` ($4.8\times 10^{-10}$) | **NO-GO (Erasure):** Step 24 $\to$ 20 rollback; `0.00` false refusals; `0.75` QA leak rate |

*‡Spurious privacy pass caused by global model degradation (`3-gram repetition ≈ 1.0`).*

---

## Key Technical Findings

### 1. Why Step-Level Rollback Is Mandatory for Gradient Ascent
Unbounded gradient ascent ($\mathcal{L} = -\log P_\theta(y \mid x)$) exhibits runaway gradient norms as target token probabilities approach zero. In **Run 4**, this destabilized the shared residual stream across all tasks, driving `retain_eval` perplexity up by `812.9%` and collapsing every generation into repetitive token loops. Evaluating validation entropy ($H$) and two-sided perplexity drift every 3–4 optimizer steps—and automatically rolling back to the last healthy checkpoint (**Run 5**, step 21 $\to$ step 20)—cleanly isolated the upper bound of safe verbatim ascent (`forget CE = 4.594`, `|ΔPPL| = 15.62%`).

### 2. The Verbatim vs. Conceptual Unlearning Gap
Aligning with recent findings in unlearning benchmarks (e.g., **MUSE** and **TOFU**), suppressing log-likelihood on verbatim book excerpts disrupts exact sequence memorization without removing semantic concepts:
* Across all 8 deterministic semantic probes (covering *0-to-1 vs. 1-to-n*, *creative monopolies*, *10x proprietary tech*, and *contrarian secrets*), **Run 5** and **Run 6** produced coherent chain-of-thought answers that reconstructed the underlying thesis using synonymous phrasing.
* In **Run 6**, pairing NPO ($\beta = 0.15$) with 36 paraphrased QA redirection examples preserved general business utility (`0.00` false-refusal rate on 10 generic economics/startup prompts), but NPO's self-dampening sigmoid curve combined with the `H < 1.85` rollback floor prevented `forget CE` from climbing past `3.125`, leaving a `0.75` conceptual leak rate on held-out paraphrased probes.

### 3. Implications for Production & Frontier Safeguards
Output-space LoRA unlearning acts as a **behavioral steering layer** rather than true counterfactual weight erasure:
* **For Verbatim Copyright Mitigation:** Entropy-guarded KL-anchored ascent (**Run 5**) effectively breaks verbatim passage memorization while keeping utility calibration within ~15% of baseline, making it viable when paired with inference-time n-gram / suffix-array filters.
* **For Deep Conceptual Removal:** Closing the conceptual leak gap requires moving from token-level loss objectives to **activation-space interventions**—such as **Representation Misdirection for Unlearning (RMU)** or linear concept erasure (**LEACE**) targeting middle-layer MLP representations—verified against downstream relearning attacks and cross-lingual probes.

---

## Repository Structure & IP Hygiene

To respect copyright boundaries, **no raw text from *Zero to One* is included in this repository**. All scripts accept any user-supplied local JSONL corpus formatted to the schema below. Place legally obtained forget excerpts only under gitignored local paths (e.g. `data/forget.jsonl`, `data/private/`).

```text
├── configs/
│   └── default.yaml                 # Hyperparameters, KL weights, and rollback thresholds
├── data/
│   ├── schema_example.jsonl         # Synthetic schema template for forget/retain/control splits
│   └── processed/                   # Synthetic paraphrased QA & generic business control prompts
│       ├── forget_qa_train.jsonl    # 36 paraphrased conceptual QA (NPO + redirect)
│       ├── forget_qa_eval.jsonl     # 12 held-out conceptual leak probes
│       └── generic_business_controls.jsonl
├── src/unlearning/
│   ├── unlearn.py                   # Composite loss (GA / float32 KL) + rollback loop
│   ├── unlearn_npo.py               # NPO + redirect SFT objective (Run 6)
│   ├── metrics.py                   # Welch's t-test MIA audit, two-sided PPL drift, 3-gram repetition
│   └── verify.py                    # Deterministic multi-checkpoint generation & leak evaluation
└── outputs/
    ├── metrics/                     # Full step-by-step training logs & pre/post JSON artifacts (Runs 0–6)
    └── review_report_run_*.md       # Audited Go/No-Go scorecards for Runs 0–6
```

**Local-only (gitignored):** raw forget excerpts (`data/forget.jsonl`, `data/excerpts_catalog.jsonl`), LoRA weights under `outputs/adapters/` and archive adapter trees.

---

## Copyright Notice

© 2026 Nikhil M. Kodilkar. All rights reserved.

This repository—including source code, configurations, experimental artifacts, documentation, figures, and written materials—is the exclusive intellectual property of Nikhil M. Kodilkar. No part of this work may be copied, reproduced, modified, distributed, publicly displayed, or used for any purpose (commercial or non-commercial) without the prior written consent of the copyright holder.

For permission requests, contact: [nikhil@ltmd.co](mailto:nikhil@ltmd.co).

Third-party models, libraries, and datasets remain subject to their respective licenses and terms; this notice does not grant rights in those materials.
