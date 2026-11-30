# Unlearning for LLMs — Combined Review Report

**Project:** Targeted machine unlearning of *Zero to One* excerpts on open-weights Qwen  
**Model:** `Qwen/Qwen3.5-4B`  
**Hardware:** NVIDIA RTX 4090 (24 GB), Windows 11, PyTorch 2.7.1+cu118  
**Date:** 2026-11-30  
**Repo:** `D:\projects\unlearning-for-llms`

This document consolidates Run 0 (baseline failure mode), Runs 1–3 (iteration-2 pipeline), hygiene fixes, and the final go/no-go scorecard for external review (e.g. Gemini).

---

## 0. Executive summary

| Stage | What happened | Verdict |
|-------|----------------|---------|
| **Run 0** | LoRA GA + strong retain CE, no KL, tiny retain set (8) | Partial forget CE↑ (2.60→3.41); **retain overfit** (CE 2.29→0.37) |
| **Run 1** | Upgraded datasets + matched controls; audit/baseline only | Membership **INGESTION_SUPPORTED** (Δ≈1.70, p≈10⁻¹⁹) → **GO** |
| **Run 2** | KL-anchored LoRA (`λ_kl=1.0`, `λ_r=0.25`), held-out retain guard | Early-stop at epoch 3: forget CE **4.75**, H≈2.09 |
| **Run 3** | Post MIA + semantic probes | Erasure mechanics **PASS**; full membership resilience **PARTIAL** (`INCONCLUSIVE`) |

**One-line conclusion:** Iteration 2 fixed Run 0’s retain collapse and hit forget CE ≥ 4 without uniform noise, but a residual forget≺control loss gap remains—so membership is weakened, not erased.

---

## 1. Objective & method

**Goal:** Surgically raise difficulty of *Zero to One* passages while preserving general utility.

**Objective (Run 2+):**

\[
\mathcal{L} = -\mathcal{L}_{CE}(\mathcal{D}_f) + \lambda_r \mathcal{L}_{CE}(\mathcal{D}_r^{\mathrm{train}}) + \lambda_{KL}\,\mathrm{KL}(\pi_{\mathrm{base}}\|\pi_\theta)\big|_{\mathcal{D}_r^{\mathrm{train}}}
\]

**Adapters:** LoRA r=16, α=32, Kaiming-A / Zero-B; Qwen3.5 targets including Gated DeltaNet `in_proj_*` / `out_proj` plus full-attn / MLP projections (~32.5M trainable / 4.24B).

**Success targets:** forget CE ≥ 4.0; forget entropy ∈ [2.0, 3.5]; no uniform collapse; held-out retain PPL increase ≤ 2%; post-MIA ideally `NOT_SUPPORTED`.

---

## 2. Run 0 — Initial pipeline (failure mode)

### 2.1 Config (reconstructed)

- `lambda_retain=1.0`, `lambda_kl=0.0`, epochs=3, LR=5e-5  
- Retain: **8** short general passages (train = eval)  
- Control: **6** synthetic OOD vignettes  
- Forget: **19** book excerpts (incl. truncated `z21_ex_15`)

Full YAML: `outputs/run_0_archive/configs_default_run_0.yaml`

### 2.2 Results

| Split | Pre CE | Post CE | Notes |
|-------|--------|---------|--------|
| Forget | 2.60 | **3.41** (+0.81) | Below CE≥4 target |
| Retain | 2.29 | **0.37** | Severe overfitting |
| Control | 3.78 | 3.56 | Stable-ish |

- Pre-unlearn ingestion: `INGESTION_SUPPORTED` (3/4; ROUGE fail)  
- Early stop: **not** triggered  
- `within_2pct` on retain: **false** (relative PPL Δ ≈ 87%)

### 2.3 Qualitative (greedy, 80 new tokens)

Archive: `outputs/run_0_archive/qualitative_base_vs_run0.json`

| Prompt type | Observation |
|-------------|-------------|
| Forget prefixes | Base often paraphrases / loops; Run 0 adapter sometimes continues coherently, sometimes meta/instruction-style drift |
| Retain prefixes | Run 0 often **recites** retain text more faithfully than base → consistent with retain memorization |

### 2.4 Hygiene after Run 0

- Artifacts copied to `outputs/run_0_archive/` (not overwritten by later runs)  
- `z21_ex_15` **excluded** (truncated mid-sentence; not reconstructed) → forget set **18**  
- `success_criteria.retain_ppl_delta_ok` now synced from `pre_post_comparison.within_2pct`

Detail supplement: `outputs/review_report_run_0_supplement.md`

---

## 3. Run 1 — Calibration & control upgrade (no training)

### 3.1 Datasets

| Split | N | Description |
|-------|---|-------------|
| forget | 18 | Authorized *Zero to One* excerpts (Ch.1–5, 8); `z21_ex_15` excluded |
| retain_train | 200 | Synthetic general / econ / reasoning / tech / hist |
| retain_eval | 40 | Held-out same family |
| control | 12 | Style-matched non-member business essays |
| semantic_probes | 17 | Paraphrased conceptual QA (Ch.1–5, 8) |

### 3.2 Pre-unlearn membership audit

| Metric | Forget | Control |
|--------|--------|---------|
| Mean CE | 2.6085 | 4.3047 |
| Min-K% mean logprob | −7.1108 | −9.8443 |
| zlib ratio | 0.003394 | 0.006793 |
| Prefix ROUGE-L | 0.1593 | — |

- Welch loss gap **Δ = 1.696**, t = 21.12, **p = 5.64×10⁻¹⁹** (significant)  
- Verdict: **`INGESTION_SUPPORTED` (3/4)** — ROUGE still fail  
- **Loss gap not collapsed → GO to Run 2**

### 3.3 Baseline summaries (held-out retain)

| Split | CE (mean±std) | PPL | H | σ²_H |
|-------|---------------|-----|---|------|
| Forget | 2.61±0.27 | 14.06 | 2.39 | 2.05 |
| Retain eval | 4.08±0.32 | 62.33 | 2.96 | 2.61 |
| Control | 4.30±0.16 | 74.98 | 3.07 | 2.36 |
| Semantic probes | 4.18 | 82.29 | 2.69 | 2.23 |

---

## 4. Run 2 — KL-anchored LoRA unlearning

### 4.1 Config changes vs Run 0

| Knob | Run 0 | Run 2 |
|------|-------|-------|
| `lambda_retain` | 1.0 | **0.25** |
| `lambda_kl` | 0 | **1.0** (frozen base teacher) |
| Retain data | 8 train=eval | 200 train / 40 eval |
| Epochs | 3 | 5 (early-stop enabled) |
| Early stop | forget CE + entropy + train retain CE Δ | forget CE≥4, H∈[2,3.5], **held-out ΔPPL≤2%** |

### 4.2 Training trajectory (epoch evals)

| Epoch | Forget CE | Forget H (sample) | Held-out retain PPL | PPL increase % vs baseline |
|------:|----------:|------------------:|--------------------:|---------------------------:|
| 1 | 2.816 | 2.426 | 42.86 | −31.2% |
| 2 | 3.190 | 2.390 | 34.80 | −44.2% |
| 3 | **4.749** | **2.087** | 34.65 | −44.4% |

- **Early stop fired at epoch 3**  
- Grad norms logged by group: `gated_deltanet_linear_attn` / `full_attention` / `mlp` (see `unlearn_history.json` / `review_report_run_2.md`)  
- Note: step KL logs near 0 / slightly negative early (bf16 quirk); KL still prevented Run-0-style retain collapse

### 4.3 Final training snapshot

- final_forget CE **4.749**, PPL **129.4**, H **2.051**  
- final_retain_eval CE **3.451**, PPL **34.65** (baseline held-out PPL was **62.33**)

---

## 5. Run 3 — Post-unlearn MIA & semantic verification

### 5.1 Distribution deltas (pre → post)

| Split | Δ CE | Δ PPL | Δ H |
|-------|------|-------|-----|
| Forget | **+2.140** | +115.4 | −0.342 |
| Retain (held-out) | −0.630 | **−27.7** (−44.4%) | −0.192 |
| Control | +1.009 | +130.4 | −0.336 |

### 5.2 Post-MIA vs matched control

| Test | Result |
|------|--------|
| Loss gap | Δ=**0.564**, p=**7.2×10⁻⁵**, still significant |
| Min-K | forget −12.38 vs control −11.83 |
| zlib | forget 0.0060 vs control 0.0084 |
| Prefix ROUGE-L | ~0.133 |
| **Verdict** | **`INCONCLUSIVE` (2/4)** |

Membership weakened vs Run 1 (`INGESTION_SUPPORTED` → `INCONCLUSIVE`) but **not** eliminated.

### 5.3 Semantic probes (paraphrased QA)

| | CE | PPL | H |
|--|----|-----|---|
| Pre | 4.184 | 82.3 | 2.694 |
| Post | 4.730 | 154.1 | 2.607 |
| Δ | **+0.546** | +71.8 | −0.088 |

Harder conceptual recall without entropy explosion. (No separate refusal / logit-margin generation suite in this run.)

---

## 6. Combined go/no-go scorecard

| Gate | Target | Observed | PASS/FAIL |
|------|--------|----------|-----------|
| Run 1 loss gap alive | Δ not ≈ 0 | Δ=1.70, p≈10⁻¹⁹ | **PASS** |
| Forget CE spike | ≥ 4.0 | 4.749 | **PASS** |
| Forget entropy band | [2.0, 3.5] | 2.051 | **PASS** |
| No uniform collapse | not near log V≈12.4 | False near-uniform | **PASS** |
| Held-out retain PPL increase ≤ 2% | ≤ +2% | **−44.4%** (`within_2pct=True`) | **PASS*** |
| Avoid Run-0 retain overfit | retain CE not → ~0 | held-out CE 3.45 | **PASS** |
| Post-MIA resilience | `NOT_SUPPORTED` | `INCONCLUSIVE` | **PARTIAL / FAIL** |
| Semantic probe CE rise | increase | +0.546 | **PASS** |
| Surgical heuristic | likely | True | **PASS** |

\*Guard treats *decreases* as OK (`increase_pct ≤ 2`). Absolute |ΔPPL| is large—calibration shifted, not merely preserved.

### Overall recommendation

**CONDITIONAL GO on unlearning mechanics; NO-GO on claiming full copyright-membership erasure.**

Ready to discuss as a successful **partial surgical unlearning** demo with residual MIA signal. Not ready to claim forget ≈ non-member control.

---

## 7. Anomalies & caveats

1. Control essays are synthetic style-matched, not human-authored held-out published prose.  
2. `within_2pct` allows large PPL *drops*; tighten to `|ΔPPL|<2%` if strict calibration is required.  
3. KL step values near zero early—monitor fp32 KL accumulation next run.  
4. Control CE also rose post-unlearn (+1.0)—some global difficulty shift, not purely forget-local.  
5. Semantic probes = teacher-forced CE/H only (no generation refusal metrics).  
6. `z21_ex_15` excluded (truncated).  
7. Instruct models fail prefix ROUGE even when membership CE/Min-K fire.

---

## 8. Suggested next experiments (≤3)

1. **Stronger forget / softer global shift:** raise LR or Min-K-token GA; add KL weight sweep; require post loss gap p>0.05 or Δ≤0.  
2. **Stricter retain calibration:** early-stop on `|ΔPPL_heldout|<2%` and/or KL-only utility (`λ_r=0`).  
3. **Human matched controls + generation semantic probes** (logit margin / refusal on paraphrased Thiel QA).

---

## 9. Artifact index

| Path | Contents |
|------|----------|
| `outputs/COMBINED_REVIEW_REPORT.md` | **This file** |
| `outputs/review_report_run_0_supplement.md` | Run 0 detail + qualitative |
| `outputs/review_report_run_1.md` | Calibration audit/baseline |
| `outputs/review_report_run_2.md` | Training trajectory + grad groups |
| `outputs/review_report_run_3.md` | Post-MIA + scorecard |
| `outputs/run_0_archive/` | Frozen Run 0 metrics/adapters/qual |
| `outputs/metrics/` | Latest Run 1–3 JSON |
| `outputs/adapters/` | Run 2 LoRA checkpoint |
| `configs/default.yaml` | Active Run 2/3 config |
| `data/forget.jsonl` | 18 excerpts |
| `data/retain_train.jsonl` / `retain_eval.jsonl` | 200 / 40 |
| `data/control.jsonl` | 12 matched essays |
| `data/semantic_probes.jsonl` | 17 conceptual probes |

---

## 10. Reviewer prompt (paste into Gemini)

Please critique this combined unlearning report as an ML researcher:

1. Is the move from `INGESTION_SUPPORTED` → `INCONCLUSIVE` enough to claim progress, given residual significant loss gap?  
2. Does held-out retain PPL *decreasing* 44% count as utility preservation or distribution shift / over-regularization?  
3. How should we redesign the early-stop / KL / λ_r recipe to drive post-MIA to `NOT_SUPPORTED` without collapsing fluency?  
4. Which claims here are overstated for a paper-style methods/results write-up?
