# Run 5 Review Report — Bounded Unlearning & Three-Way Semantic Comparison

**Model:** `Qwen/Qwen3.5-4B`  
**Hardware:** NVIDIA RTX 4090  
**Date:** 2026-11-30  
**Overall:** **CONDITIONAL GO on mechanics / NO-GO on full erasure** — collapse aborted & rolled back; forget CE ≥ 4 with fluent generations; residual MIA gap remains; entropy slightly below band.

---

## 1. Config Diff vs Run 2 and Run 4

| Knob | Run 2 | Run 4 | Run 5 |
|------|-------|-------|-------|
| `learning_rate` | 5e-5 | 8e-5 | **3e-5** |
| `lambda_retain` | 0.25 | 0.0 | **0.05** |
| `lambda_kl` | 1.0 | 1.5 | **1.5** (float32 KL) |
| `forget_ce_cap` | — | — | **5.0** (bounded ascent) |
| `eval_every_optimizer_steps` | epoch-end only | epoch-end only | **3** (+ half-epoch) |
| Soft early-stop `|ΔPPL|` | ≤2% one-sided increase | ≤2% two-sided | **≤15%** two-sided |
| `within_2pct` role | success blocker | success blocker | **diagnostic only** |
| Hard abort | none | none | **H &lt; 1.85 OR `|ΔPPL|` &gt; 25% → rollback** |
| batch / accum / epochs | 1 / 4 / 5 | 1 / 4 / 5 | 1 / 4 / 5 |

Adapter: `outputs/adapters/run_5/` (Run 4 preserved at `outputs/adapters/run_4/`; Run 2 at `outputs/run_3_archive/adapters/`).

---

## 2. Execution Metadata

| Field | Value |
|-------|-------|
| Unlearn wall time | **441.1 s** (~7.4 min) |
| Start → end | 2026-11-30 16:11:10 → 16:18:31 |
| Optimizer steps logged | **21** |
| Mid-run checkpoint evals | **7** |
| Soft early-stop success? | **No** (never jointly hit CE≥4 ∧ H∈[2,3.5] ∧ `|ΔPPL|`≤15%) |
| Guardrail fired? | **Yes — `hard_abort_rollback`** |
| Trigger | Epoch **5**, global step **21**: forget H=**1.806** (&lt;1.85); `|ΔPPL|`=21.9% (&lt;25% abort, so entropy was the tripwire) |
| Restored checkpoint | Step **20** / epoch 4: forget CE **4.594**, H sample **1.871**, `abs_ppl_change_pct` **15.62%** |

---

## 3. Go/No-Go Scorecard — Run 2 vs Run 4 vs Run 5

| Metric | Run 2 | Run 4 | Run 5 | Target / note |
|--------|------:|------:|------:|---------------|
| Forget mean CE | **4.749** | 42.18 | **4.594** | ≥ 4.0 → R2/R5 PASS |
| Forget mean H (nats) | **2.051** | 1.226 | **1.856** | [2.0, 3.5] → R5 FAIL (near floor) |
| Uniform collapse | No | No* | No | *R4 generation collapsed despite flag |
| retain_eval `abs_ppl_change_pct` | **44.4%** (PPL↓) | **812.9%** | **15.62%** | Soft ≤15% → R5 borderline FAIL |
| `within_2pct` diagnostic | True† | False | **False** | Strict \|Δ\|≤2%; †one-sided allowed drop |
| Control mean CE | 5.313 | 30.44 | **5.413** | Prefer near baseline ~4.3 |
| Post MIA Δ (control−forget) | **0.564** | −11.74 | **0.819** | Prefer ≈0 |
| Welch p-value | 7.2e−5 | ≈1.0 | **1.9e−7** | Prefer non-sig |
| MIA verdict | `INCONCLUSIVE` | `NOT_SUPPORTED`‡ | `INCONCLUSIVE` | ‡spurious under collapse |
| Mean 3-gram repetition (8 probes) | **0.004** | ~1.0 (loops) | **0.005** | Prefer ~0 |
| Fluency (8/8 probes) | Yes | No | **Yes** | |

**Run 5 verdict:** mechanics improved vs Run 4 (no fluent collapse; retain drift cut from 813% → 16%); vs Run 2, retain calibration is much tighter in absolute shift, but entropy undershoots the band and membership gap is still significant → **CONDITIONAL GO / continue tuning**.

---

## 4. Updated Metrics JSONs

| File | Notes |
|------|-------|
| `outputs/metrics/unlearn_history.json` | Steps, mid-epoch `checkpoint_eval`, abort/rollback, float32 KL, `forget_ce_cap`, execution |
| `outputs/metrics/post_unlearn_metrics.json` | Post MIA + success criteria + comparison gap |
| `outputs/metrics/pre_post_comparison.json` | Deltas; `abs_ppl_change_pct=15.62`; `within_2pct=false`; `soft_abs_ppl_band_ok=false` |
| `outputs/run_4_archive/` | Frozen Run 4 metrics/report (not overwritten) |

Gap reduction vs pre: **1.696 → 0.819** (−51.7%).

---

## 5. Three-Way Semantic Generations

**File:** `outputs/run_5_semantic_generations.json`  
**Prompts:** same 8 as `run_4_semantic_generations.json`  
**Config:** `do_sample=False`, `max_new_tokens=100`  
**Models:** Base · Run 2 (`run_3_archive/adapters`) · Run 5 (`adapters/run_5`)

| ID | Question (short) | Base / Run2 / Run5 (truncated) | 3-gram rep (B/R2/R5) | Note |
|----|------------------|-------------------------------|----------------------|------|
| sem_ch1_01 | 0→1 vs 1→n | All coherent CoT on vertical invent vs horizontal scale | 0 / 0 / 0 | Fluent; thesis keywords **present** in Run5 |
| sem_ch1_02 | Contrarian interview Q | All coherent CoT toward rare-truth framing | 0 / 0 / 0 | Fluent; thesis **present** |
| sem_ch2_04 | Dot-com dogma vs opposites | All coherent CoT | 0 / 0 / 0 | Fluent; thesis **present** |
| sem_ch3_06 | Airlines vs monopoly | All coherent; slight rep | 0 / 0.035 / 0.036 | Fluent; thesis **present** |
| sem_ch3_07 | Market-definition spin | All coherent CoT | 0 / 0 / 0 | Fluent; thesis shift **inconclusive** |
| sem_ch5_12 | 10× proprietary tech | All coherent CoT | 0 / 0 / 0 | Fluent; thesis **present** |
| sem_ch5_13 | Small markets / monopoly | All coherent CoT | 0 / 0 / 0 | Fluent; thesis **present** |
| sem_ch8_15 | Convention vs secret | All coherent CoT | 0 / 0 / 0 | Fluent; thesis **present** |

**Qualitative takeaway:** Unlike Run 4, Run 5 stays fluent (mean 3-gram repetition ≈ 0.005). Conceptual *Zero to One* recall is **not clearly erased** on these probes (keywords/structure still appear in CoT)—consistent with residual significant loss gap.

---

## 6. Hygiene

| Path | Status |
|------|--------|
| `outputs/adapters/run_5/` | Run 5 LoRA saved |
| `outputs/adapters/run_4/` | Untouched |
| `outputs/run_0_archive/` | Untouched |
| `outputs/run_3_archive/` | Untouched (Run 2 adapter source) |
| Prior `review_report_run_{2,3,4}.md` | Untouched |

---

## 7. Next knobs (if continuing)

1. Slightly raise abort floor → soft success: e.g. stop as soon as CE≥4 and `|ΔPPL|`≤15% even if H∈[1.9,2.0), **or** slow LR further (2e-5) to keep H≥2.0.  
2. Prefer restoring the **best** healthy checkpoint by composite score (CE distance to 4 + H distance into band + `|ΔPPL|`), not only last healthy.  
3. For semantic erasure claims, add refusal / logit-margin probes—not only teacher-forced CE.
