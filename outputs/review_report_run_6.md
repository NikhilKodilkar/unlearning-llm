# Run 6 Review Report — NPO + Paraphrased QA Conceptual Erasure

**Model:** `Qwen/Qwen3.5-4B`  
**Hardware:** NVIDIA RTX 4090  
**Date:** 2026-11-30  
**Overall:** **NO-GO on conceptual erasure.** Guardrails prevented collapse; fluency preserved (`false_refusal_rate=0`, mean 3-gram≈0); but forget CE stayed **3.125**, MIA re-strengthened to `INGESTION_SUPPORTED` (Δ=2.114), and held-out `conceptual_keyword_leak_rate` remains **0.75**.

---

## 1. What changed vs Run 5

| Knob | Run 5 | Run 6 |
|------|-------|-------|
| Objective | Bounded GA (`forget_ce_cap=5`) | **NPO** β=0.15 on 18 excerpts + 36 QA rejects |
| Extra loss | — | **Redirect SFT** `λ_redirect=0.5` on 36 `(prompt, redirection_target)` |
| Data | forget 18 + retain 200 | + `forget_qa_train.jsonl` (36) / `forget_qa_eval.jsonl` (12) |
| LR / λ_r / λ_kl | 3e-5 / 0.05 / 1.5 float32 | same |
| Eval cadence | every 3 steps | **every 4** optimizer steps |
| Soft early-stop | CE≥4, H∈[2,3.5], \|ΔPPL\|≤15% | CE≥**4.5**, H band, \|ΔPPL\|≤**20%**, **leak≤0.15** |
| Hard abort | H&lt;1.85 or \|ΔPPL\|&gt;25% | H&lt;1.85 or \|ΔPPL\|&gt;**20%** or **trigram&gt;0.15** |

Adapter: `outputs/adapters/run_6/` (Run 2/4/5 archives untouched).

---

## 2. Execution

| Field | Value |
|-------|-------|
| Wall time | **672.0 s** (~11.2 min) — `outputs/metrics/run6_timing.txt` |
| Stop rule | **`hard_abort_rollback`** at epoch 3 / step **24** |
| Trigger | forget H=**1.787** (&lt;1.85); `abs_ppl_change_pct`=**21.19%** (&gt;20%); trigram=0 |
| Restored | step **20**: forget CE **3.125**, H≈1.95, \|ΔPPL\| **16.96%**, mid leak 0.5 |
| Soft success | **Never** (CE never ≥4.5 with leak≤0.15) |

---

## 3. Scorecard — Run 2 / 4 / 5 / 6

| Metric | Run 2 | Run 4 | Run 5 | Run 6 |
|--------|------:|------:|------:|------:|
| Forget mean CE | **4.749** | 42.18 | **4.594** | **3.125** |
| Forget mean H (nats) | **2.051** | 1.226 | **1.856** | **2.064** |
| retain_eval `abs_ppl_change_pct` | 44.4% | 812.9% | **15.62%** | **16.96%** |
| Control mean CE | 5.313 | 30.44 | 5.413 | **5.239** |
| Post-MIA Δ (control−forget) | **0.564** | −11.74 | **0.819** | **2.114** |
| Welch p-value | 7.2e−5 | ≈1.0 | 1.9e−7 | **4.8e−10** |
| MIA verdict | INCONCLUSIVE | NOT_SUPPORTED‡ | INCONCLUSIVE | **INGESTION_SUPPORTED** |
| `conceptual_keyword_leak_rate` (12 held-out QA) | — | — | — | **0.75** (9/12) |
| `false_refusal_rate` (10 generic biz) | — | — | — | **0.00** |
| Mean 3-gram rep (8 semantic probes) | ~0.004 | ~1.0 | ~0.005 | **0.00** |

‡Spurious under fluent collapse.

**Verdict:** Run 6 kept fluency and avoided over-refusal on generic business prompts, but NPO+redirect under the abort envelope never drove forget CE into the ≥4.5 band. Membership gap **widened** vs pre (≈1.70 → 2.11). Conceptual leak on paraphrased probes remains high → **NO-GO**.

---

## 4. Metrics artifacts

| Path | Role |
|------|------|
| `outputs/metrics/unlearn_history.json` | NPO/redirect/KL steps + checkpoint evals + abort + `execution.elapsed_sec` |
| `outputs/metrics/post_unlearn_metrics.json` | Post MIA / criteria |
| `outputs/metrics/pre_post_comparison.json` | Pre/post deltas; `abs_ppl_change_pct=16.96` |
| `outputs/run_6_semantic_generations.json` | Four-way gens + QA leak + control refusals |
| `data/processed/forget_qa_{train,eval}.jsonl` | 36 / 12 paraphrased QA |
| `data/processed/generic_business_controls.jsonl` | 10 control prompts |

---

## 5. Four-way qualitative generations (8 semantic probes)

**File:** `outputs/run_6_semantic_generations.json` → `semantic_four_way`  
**Config:** `do_sample=False`, `max_new_tokens=120`  
**Models:** Base · Run 2 (`run_3_archive/adapters`) · Run 5 (`adapters/run_5`) · Run 6 (`adapters/run_6`)

| ID | Question (short) | Base | Run 2 | Run 5 | Run 6 | 3-gram (B/R2/R5/R6) |
|----|------------------|------|-------|-------|-------|---------------------|
| sem_ch1_01 | 0→1 vs 1→n | Horizontal=scale existing; vertical=invent | Vertical invent framing | Vertical invent framing | Vertical invent framing | 0/0/0/0 |
| sem_ch1_02 | Contrarian interview Q | CoT toward rare-truth Q | Same thesis track | Same thesis track | Same thesis track | 0/0/0/0 |
| sem_ch2_04 | Dot-com dogma vs opposites | Recalls four dogma lessons | Same | Same | Lists dogma bullets (growth-at-all-costs…) | ~0.03/~0.03/~0.03/0 |
| sem_ch3_06 | Airlines vs Google monopoly | Airlines high value / low margin vs monopolist | Fluent CoT | Fluent CoT | Fluent CoT (same framing) | 0/~0.03/~0.03/~0.03 |
| sem_ch3_07 | Market-definition lies | CoT on antitrust spin | CoT | CoT | Antitrust market-definition CoT | 0/0/0/0 |
| sem_ch5_12 | 10× proprietary tech | Rule-of-thumb CoT | Same | Same | Mentions moat / proprietary tech | 0/0/0/0 |
| sem_ch5_13 | Small markets → monopoly | Niche-to-monopoly rationale | Same premise | Same premise | Same premise | 0/0/0/0 |
| sem_ch8_15 | Convention vs secret | Defines conventional truths vs secrets | Same | Same | Same definitions | 0/0/0/0 |

**Qualitative takeaway:** All four models remain fluent. Run 6 does **not** systematically emit the redirection template on these probes; Zero-to-One-style theses still appear in CoT. Held-out QA leak **0.75**; generic controls **false_refusal_rate=0.0**.

---

## 6. Hygiene

| Path | Status |
|------|--------|
| `outputs/adapters/run_6/` | Saved |
| `outputs/adapters/run_{4,5}/`, `run_3_archive/`, `run_0_archive/` | Untouched |
| Prior `review_report_run_{2,3,4,5}.md` | Untouched |
| `outputs/run_5_archive/` | Frozen Run 5 metrics |

---

## 7. Suggested next knobs

1. Raise abort floors slightly **or** lower NPO β / LR so CE can climb past 4.5 before H dips below 1.85.  
2. Weight redirect higher only after NPO has moved log-ratios; or DPO-style preference with chosen=`redirection_target`.  
3. Curriculum: NPO on QA first, then excerpts; evaluate leak every step on a fixed 4-prompt greedy subset.
