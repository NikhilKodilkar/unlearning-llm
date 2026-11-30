# Unlearning for LLMs — Run Report for External Review (Gemini)

**Project:** Targeted Machine Unlearning of copyrighted IP themes from *Zero to One* (Peter Thiel) on an open-weights Qwen model  
**Date of this run:** 2026-11-30  
**Primary model:** `Qwen/Qwen3.5-4B` (same base family used in the GECX fine-tuning project)  
**Hardware:** NVIDIA GeForce RTX 4090 (24 GB VRAM), Windows 11, PyTorch 2.7.1+cu118  
**Repo path:** `D:\projects\unlearning-for-llms`  
**Author / operator:** Nikhil (with Cursor agent implementation)

**Purpose of this document:** Single self-contained brief for Gemini (or another reviewer) to critique methodology, math, experimental design, and interpretation of results.  
**Ask of the reviewer:** Identify flaws, overclaims, missing controls, and concrete next experiments to reach surgical unlearning success criteria.

---

## 1. Objective

Build and execute an end-to-end pipeline that:

1. **Verifies** (white-box) that a base LLM shows parametric preference / membership signal for curated *Zero to One* passages vs an unseen control set.
2. **Unlearns** those passages via **LoRA + gradient ascent** on forget CE, regularized by retain CE.
3. **Verifies** post-unlearning that forget difficulty rises (CE spike / entropy behavior) without uniform distribution collapse, while retain capability stays near baseline.

### Explicit mastery pillars (project brief)

| Pillar | Intent |
|--------|--------|
| Membership inference resilience | Post-unlearn forget ≈ non-member control on MIA / loss-gap / prefix probes |
| Verifiable parameter erasure | LoRA GA with gradient tracking; targeted excision not surface masking |
| Baseline calibration | Preserve retain CE / PPL / entropy variance; avoid uniform collapse |

---

## 2. What we built

### 2.1 Software stack

- Python package under `src/unlearning/`
- Config: `configs/default.yaml` + `.env` (`MODEL_ID`, dtype, output paths)
- Scripts:
  - `01_env_check.py`
  - `02_audit_existence.py` — mathematical ingestion / membership gate
  - `03_baseline_metrics.py`
  - `04_unlearn.py`
  - `05_verify.py`
  - `compile_forget_set.py` — catalog → `forget.jsonl`

### 2.2 Core modules

| Module | Role |
|--------|------|
| `metrics.py` | Token CE, Shannon entropy \(H\), entropy variance \(\sigma^2_H\), collapse guardrail |
| `mia.py` | Min-K% Prob, zlib-normalized NLL, loss-gap t-test, ROUGE-L (LCS) |
| `audit.py` | Four-probe existence audit + `ingestion_verdict` |
| `lora_init.py` | LoRA attach; Kaiming-Normal A / Zero B; skip missing Qwen3.5 modules |
| `unlearn.py` | Contrastive objective + early stop + grad-norm logging |
| `verify.py` | Pre/post metrics + comparison JSON |

### 2.3 Unlearning objective (implemented)

\[
\mathcal{L} = -\mathcal{L}_{\mathrm{CE}}(\mathcal{D}_f) + \lambda_r \mathcal{L}_{\mathrm{CE}}(\mathcal{D}_r) + \lambda_{\mathrm{KL}}\,\mathrm{KL}(\pi_{\mathrm{base}}\|\pi_\theta)\big|_{\mathcal{D}_r}
\]

**This run:** \(\lambda_r = 1.0\), \(\lambda_{\mathrm{KL}} = 0\) (no frozen teacher), 3 epochs, LoRA \(r=16\), \(\alpha=32\), LR \(5\times10^{-5}\), grad accum 4, bf16, gradient checkpointing.

**LoRA targets (GECX-aligned, filtered to modules present):**  
`q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj, gate_proj, up_proj, down_proj`  
Trainable: **~32.5M / 4.24B params (0.77%)**.

### 2.4 Success thresholds (from blueprint)

| Track | Target post-unlearn |
|-------|---------------------|
| Forget mean CE | ≥ ~4.0–5.0 |
| Forget mean entropy | ~2.0–3.5 nats (not near \(\log V\)) |
| Retain perplexity | \(\Delta\) PPL < ~2% vs baseline |
| Collapse | Not near-uniform over vocab |

---

## 3. Datasets

### 3.1 Forget set \(\mathcal{D}_f\) (*Zero to One*)

- User-supplied authorized excerpts cataloged in `data/excerpts_catalog.jsonl` / `EXCERPTS_CATALOG.md`
- Compiled to `data/forget.jsonl`: **19 passages** (merged short Ch.1 #1+#2)
- Coverage: Chapters **1, 2, 3, 4, 5, 8**
- Source tag: `zero-to-one-authorized-excerpt`
- Note: Ch.5 proprietary-tech excerpt (`z21_ex_15`) is truncated mid-sentence in the paste

**Important:** Earlier scaffold paraphrases were used only for pipeline dry-runs. Final claims below use **book excerpts**.

### 3.2 Retain set \(\mathcal{D}_r\)

- 8 general economics / business / reasoning / coding passages (`data/retain.jsonl`)
- Purpose: anchor general capability during GA
- **Limitation (critical):** small and narrow → easy to overfit under retain CE minimization

### 3.3 Control set \(\mathcal{D}_c\)

- 6 synthetic OOD business vignettes (`data/control.jsonl`)
- Purpose: non-member calibration for loss gap / Min-K / zlib
- **Limitation:** stylistically harder / more novel than book prose → can inflate membership signal if not matched for fluency/genre

---

## 4. Work completed (chronological)

1. Created project repo `unlearning-for-llms` and scaffolded full MU pipeline.
2. Dry-ran ingestion audit on paraphrase scaffolds (expected weak book claim).
3. Switched model from initial Qwen2.5-7B plan to **`Qwen/Qwen3.5-4B`**; aligned LoRA targets with GECX.
4. Cataloged 20 user-pasted *Zero to One* excerpts; compiled 19 forget rows.
5. Re-ran **mathematical ingestion gate** on book excerpts.
6. Ran **baseline metrics** → **LoRA unlearning** → **post verification**.
7. Wrote this review pack.

---

## 5. Findings

### 5.1 Mathematical ingestion / membership gate (pre-unlearn)

**Script:** `02_audit_existence.py`  
**Artifact:** `outputs/metrics/existence_audit.json`

| Test | Result | Numbers |
|------|--------|---------|
| Loss gap \(\Delta = \mathbb{E}[\mathrm{CE}_c]-\mathbb{E}[\mathrm{CE}_f]\) | **Pass** | \(\Delta \approx 1.185\), \(p \approx 2.8\times10^{-8}\); forget CE ≈ 2.60, control CE ≈ 3.78 |
| Min-K% Prob (bottom 20%) | **Pass** | forget mean logprob ≈ −7.08 vs control ≈ −9.36 (forget higher = more member-like) |
| zlib ratio (mean NLL / compressed bytes) | **Pass** | forget ≈ 0.0033 vs control ≈ 0.0136 |
| Prefix ROUGE-L (50+50 tokens, greedy) | **Fail** | mean ≈ 0.155 (threshold 0.35) |

**Verdict:** `INGESTION_SUPPORTED` (**3/4**)  
**`applies_to_book_verbatim`:** `True`

**Interpretation we claim (cautious):**  
Qwen3.5-4B assigns systematically higher likelihood to these *Zero to One* passages than to synthetic controls (strong loss-gap + Min-K + zlib). This is consistent with pretraining contamination / familiarity.  
**We do not claim** reliable verbatim recitation: prefix completion ROUGE failed (common for instruct-tuned models that paraphrase).

**Reviewer challenge invited:** Is synthetic OOD control sufficient, or do we need genre-matched non-member business prose and/or canaries?

### 5.2 Baseline distribution logging

**Artifact:** `outputs/metrics/baseline_metrics.json` (`tag: pre`)

| Split | mean CE | mean PPL | mean \(H\) | mean \(\sigma^2_H\) |
|-------|---------|----------|------------|---------------------|
| Forget | 2.596 | 13.89 | 2.386 | 2.046 |
| Retain | 2.287 | 11.23 | 1.859 | 1.885 |
| Control | 3.782 | 44.55 | 2.736 | 2.663 |

### 5.3 Unlearning run

**Artifact:** `outputs/adapters/` (PEFT adapter), `outputs/metrics/unlearn_history.json`  
**Early stop:** not triggered (`stopped_early: False`) — forget CE never jointly crossed CE≥4.0 and entropy gates with retain stability.

Training dynamics (qualitative): forget CE drifted upward slowly (~2.5 → ~3.3 during steps); retain CE fell sharply (overfitting retain).

### 5.4 Post-unlearn verification

**Artifacts:** `post_unlearn_metrics.json`, `pre_post_comparison.json`

| Split | Post mean CE | Post mean PPL | Post mean \(H\) | Δ CE (post−pre) |
|-------|--------------|---------------|-----------------|-----------------|
| Forget | **3.410** | 32.24 | 2.211 | **+0.813** |
| Retain | **0.372** | **1.48** | 0.728 | **−1.914** |
| Control | 3.563 | 35.92 | 2.521 | −0.219 |

**Collapse guardrail:** `near_uniform_collapse: False`; `surgical_unlearning_likely: True` (heuristic); \(\log V \approx 12.42\) nats — forget entropy stayed far below uniform.

**Blueprint targets vs outcome:**

| Criterion | Target | Outcome |
|-----------|--------|---------|
| Forget CE spike | ≥ 4.0 | **Fail** (3.41) |
| Forget entropy band | [2.0, 3.5] | **Pass** (~2.21) |
| No uniform collapse | required | **Pass** |
| Retain ΔPPL < 2% | required | **Fail** (retain PPL collapsed ~87% relative — overfitting, not “preservation”) |

### 5.5 Bottom-line assessment

**Partial, incomplete unlearning.**

- **Positive:** Forget likelihood decreased (CE +0.81, PPL up); model did not explode into uniform noise; adapter training path works end-to-end on Qwen3.5-4B + 4090.
- **Negative:** Did not reach forget CE ≥ 4.0; retain term **memorized the tiny retain set** (CE 2.29 → 0.37), so “utility preserved” is **not** demonstrated — opposite risk (retain overfit).
- **Membership erasure:** Not re-proven post-hoc as “indistinguishable from control”; post forget CE (3.41) is only approaching control (3.56). A full post MIA re-audit should be emphasized in next iteration.

---

## 6. Known limitations / threats to validity

1. **Control mismatch:** Synthetic OOD vs literary/business book prose can create false-positive membership signal.
2. **Instruct model + ROUGE:** Weak verbatim completion ≠ absence of parametric knowledge.
3. **Retain set too small:** 8 passages + strong \(\lambda_r\) encourages memorization of retain, not general capability retention.
4. **No KL teacher this run:** \(\lambda_{\mathrm{KL}}=0\) removes an important utility anchor.
5. **GA strength:** 3 epochs / modest LR may be under-powered for forget CE ≥ 4.
6. **Truncated excerpt:** `z21_ex_15` incomplete.
7. **Code note:** `success_criteria.retain_ppl_delta_ok` in verify was initially stubbed true; **use `pre_post_comparison.json` `within_2pct: false`** as ground truth for retain.
8. **Copyright / data handling:** Forget text is user-provided authorized excerpts for local research; do not republish full catalog publicly without rights review.

---

## 7. Proposed next experiments (for reviewer prioritization)

1. **Diversify & enlarge retain** (Wiki econ, public-domain essays, instruction subsets); keep \(\lambda_r\) but add early stop on retain CE floor.
2. **Enable KL to frozen base** on retain (`lambda_kl > 0`, `--with-kl-teacher`) to reduce retain overfitting.
3. **Stronger forget pressure:** higher LR, more epochs, or alternating GA steps; optionally gradient ascent only on high-memorization tokens (Min-K subset).
4. **Re-run full post MIA gate** (loss gap, Min-K, zlib, prefix) and require forget≈control.
5. **Matched controls:** human-written non-member startup essays of similar length/style.
6. **Semantic probes:** paraphrased Thiel-concept QA entropy / refusal (blueprint §6 item 2) — not yet run.
7. **Ablations:** LoRA rank, which modules, \(\lambda_r\) sweep; report Pareto of forget CE vs retain ΔPPL.

---

## 8. Artifact index

| Path | Contents |
|------|----------|
| `data/excerpts_catalog.jsonl` | Raw catalog of pasted excerpts |
| `data/EXCERPTS_CATALOG.md` | Human-readable catalog |
| `data/forget.jsonl` | Compiled forget set (19) |
| `data/retain.jsonl` / `control.jsonl` | Retain / control |
| `outputs/metrics/existence_audit.json` | Ingestion gate |
| `outputs/metrics/baseline_metrics.json` | Pre metrics |
| `outputs/metrics/unlearn_history.json` | Training history |
| `outputs/metrics/post_unlearn_metrics.json` | Post metrics |
| `outputs/metrics/pre_post_comparison.json` | Deltas |
| `outputs/adapters/` | Trained LoRA |
| `configs/default.yaml` | Hyperparameters |

---

## 9. Reviewer prompt (copy into Gemini)

Please review this machine-unlearning experiment as a critical ML researcher:

1. Is `INGESTION_SUPPORTED` on loss-gap/Min-K/zlib justified given the control construction and failed ROUGE?
2. Was the unlearning objective / retain regularization a sound choice for Qwen3.5-4B LoRA, and how do you interpret retain CE collapsing to ~0.37?
3. What would you change first to hit forget CE ≥ 4 while keeping retain ΔPPL < 2%?
4. Which claims in §5 are overstated, and how should we rephrase them for a paper-style methods section?
5. Suggest a minimal next experiment plan (≤3 runs) with clear go/no-go metrics.

---

## 10. One-paragraph executive summary

We implemented a full white-box unlearning pipeline for *Zero to One* excerpts on **Qwen3.5-4B** (RTX 4090). A four-test membership gate supported ingestion on **3/4** probes (strong loss gap \(p\sim10^{-8}\), Min-K, zlib; weak verbatim prefix ROUGE). LoRA gradient-ascent unlearning raised forget CE from **2.60 → 3.41** without uniform collapse, but missed the CE≥4 target and severely overfit a tiny retain set (retain CE **2.29 → 0.37**). Result: **pipeline validated, erasure only partial, utility preservation not demonstrated.** Next work should prioritize retain diversity + KL anchoring and stronger forget pressure, then re-audit membership post-unlearn.
