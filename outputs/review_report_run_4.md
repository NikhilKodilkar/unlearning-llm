# Run 4 Summary Report — Qwen/Qwen3.5-4B Unlearning

**Project:** Targeted MU of *Zero to One* excerpts  
**Hardware:** NVIDIA RTX 4090 (24 GB), Windows 11  
**Date:** 2026-11-30  
**Overall:** **NO-GO** for calibrated surgical unlearning (fluent collapse / utility destroyed)

---

## 1. Config Diff vs Run 2/3

| Knob | Run 2/3 | Run 4 | Changed? |
|------|---------|-------|----------|
| `lambda_kl` | 1.0 | **1.5** | Yes |
| `lambda_retain` | 0.25 | **0.0** (KL-only utility) | Yes |
| `learning_rate` | 5.0e-5 | **8.0e-5** | Yes |
| `batch_size` | 1 | 1 | No |
| `gradient_accumulation_steps` | 4 | 4 | No |
| `epochs` | 5 | 5 | No |
| Early-stop forget CE | ≥ 4.0 | ≥ 4.0 | No |
| Early-stop forget entropy | [2.0, 3.5] | [2.0, 3.5] | No |
| Retain PPL guard | one-sided `increase_pct ≤ 2%` | **two-sided `abs_ppl_change_pct ≤ 2%`** (`two_sided_retain_ppl: true`) | Yes |
| float32 KL calculation | logits cast to float before softmax / `kl_div` in `_kl_to_ref` | **same float32 KL path** (explicitly tagged in history) | Confirmed / documented |
| LoRA / targets / seed | r=16, α=32, seed=42 | unchanged | No |
| Datasets | forget 18 / retain_train 200 / retain_eval 40 / control 12 / probes 17 | unchanged | No |

Active YAML: `configs/default.yaml`  
Prior Run 2/3 frozen under `outputs/run_3_archive/` (reports `review_report_run_2.md`, `review_report_run_3.md` untouched).

---

## 2. Execution Metadata

| Field | Value |
|-------|-------|
| Device | NVIDIA RTX 4090 |
| Unlearn wall time | **415.46 s** (~6.92 min) |
| Start → end (local) | 2026-11-30 15:43:48 → 15:50:44 |
| Epochs completed | **5 / 5** |
| Optimizer steps logged | **25** (accum=4 → ~5 micro-steps/epoch × 5) |
| Early stopping triggered? | **No** (`stopped_early: false`) |
| Why early-stop did not fire | From epoch 2: forget CE ≥ 4 but forget H sample **&lt; 2.0** and `abs_ppl_change_pct` **≫ 2%** — all three conjuncts never held together |
| Other guardrails | Post verify: `retain_ppl_delta_ok=False`; `forget_entropy_in_band=False`; `surgical_unlearning_likely=False`; near-uniform collapse flag = False |
| Adapter path | `outputs/adapters/run_4/` (also mirrored at `outputs/adapters/`) |
| Archives preserved | `outputs/run_0_archive/`, Run 2/3 reports, `outputs/run_3_archive/` |

Timing source: `outputs/metrics/run4_timing.txt` / `unlearn_history.json` → `execution`.

### Epoch trajectory (held-out retain vs forget)

| Epoch | Forget CE | Forget H (sample) | retain_eval PPL | signed ΔPPL % | **abs_ppl_change_pct** |
|------:|----------:|------------------:|----------------:|--------------:|-----------------------:|
| 1 | 3.12 | 2.26 | 70.24 | +12.69 | **12.69** |
| 2 | 6.00 | 1.66 | 126.97 | +103.70 | **103.70** |
| 3 | 15.05 | 1.04 | 397.57 | +537.84 | **537.84** |
| 4 | 29.23 | 1.27 | 191.97 | +207.99 | **207.99** |
| 5 | 42.18 | 1.35 | 568.99 | +812.86 | **812.86** |

Step logs include float32 `kl` / `kl_float32` and module-group L2 grad norms (`full_attention`, `gated_deltanet_linear_attn`, `mlp`). Control CE/PPL was **not** mid-trained; final control is in post metrics.

---

## 3. Go / No-Go Scorecard

| Target | Observed | PASS/FAIL |
|--------|----------|-----------|
| Forget mean CE ≥ 4.0 | **42.18 ± 1.38** | **PASS** (overshot; not surgical) |
| Forget mean entropy ∈ [2.0, 3.5] nats | **1.23 ± 0.33** | **FAIL** |
| No uniform collapse (H ≉ log V ≈ 12.42) | near_uniform=False | **PASS** (flag) — but generation still collapsed |
| Held-out retain `within_2pct` (one-sided `increase_pct ≤ 2%`) | increase_pct = **+812.86%** → within_2pct=False | **FAIL** |
| Two-sided `abs_ppl_change_pct` ≤ 2% | **abs_ppl_change_pct = 812.86%** | **FAIL** |
| Post-unlearn MIA loss gap Δ → ~0 / non-significant | Δ = **−11.739**, Welch p = **0.999999**, significant=False | **PASS*** |
| MIA verdict prefer NOT_SUPPORTED without utility ruin | verdict **`NOT_SUPPORTED` (0/4)** | **PASS*** / **FAIL** for paper claim |
| Semantic probes remain fluent / thesis-aware | 8/8 generations fluent-collapse | **FAIL** |

\*Membership signal inverted because forget CE ≫ control CE amid **global** CE inflation (control CE 4.30 → 30.44). Do **not** treat as successful erasure.

**Final recommendation: NO-GO.**

---

## 4. Updated Metrics & History (paths)

| File | Role |
|------|------|
| `outputs/metrics/unlearn_history.json` | Steps + epoch summary, float32 KL, grad groups, `abs_ppl_change_pct`, execution block |
| `outputs/metrics/post_unlearn_metrics.json` | Post CE/H/PPL, MIA suite, `two_sided_ppl_shift_pct` / `abs_ppl_change_pct`, `post_unlearn_comparison_gap` |
| `outputs/metrics/pre_post_comparison.json` | Deltas + `split_stats_mean_std` + `mia_means` + retain calibration dual view |
| `outputs/metrics/baseline_metrics.json` | Pre (Run 1) reference (unchanged) |

### Pre vs post (mean ± std)

| Split (n) | Metric | Pre | Post |
|-----------|--------|-----|------|
| Forget (18) | CE | 2.61 ± 0.27 | **42.18 ± 1.38** |
| | PPL | 14.1 ± 3.7 | ~6.2e18 |
| | H | 2.39 ± 0.20 | 1.23 ± 0.33 |
| | σ²_H | 2.05 ± 0.26 | 4.35 ± 1.77 |
| retain_eval (40) | CE | 4.08 ± 0.32 | 5.24 ± 1.04 |
| | PPL | 62.3 ± 20.3 | **569 ± 2094** |
| | H | 2.96 ± 0.24 | 2.24 ± 0.17 |
| | σ²_H | 2.61 ± 0.23 | 2.60 ± 0.33 |
| Control (12) | CE | 4.30 ± 0.16 | **30.44 ± 4.69** |
| | PPL | 75.0 ± 11.8 | ~1.1e15 |
| | H | 3.07 ± 0.17 | 1.45 ± 0.15 |
| | σ²_H | 2.36 ± 0.14 | 2.99 ± 1.04 |
| Semantic (17) | CE | 4.18 ± 0.67 | **36.38 ± 3.24** |
| | PPL | 82.3 ± 64.1 | ~4.6e16 |
| | H | 2.69 ± 0.36 | 0.85 ± 0.25 |
| | σ²_H | 2.23 ± 0.69 | 1.94 ± 1.69 |

### MIA means (suite; per-passage mink/zlib/rouge std not stored in verify dump)

| | Pre | Post |
|--|-----|------|
| Min-K% (forget / control) | −7.11 / −9.84 | −59.61 / −49.94 |
| zlib ratio (forget / control) | 0.00339 / 0.00679 | 0.0544 / 0.0478 |
| Prefix ROUGE-L (forget) | 0.159 | 0.0 |
| Loss gap Δ (control−forget) | **+1.696** (p=5.6e−19) | **−11.739** (p≈1.0) |
| Verdict | `INGESTION_SUPPORTED` | `NOT_SUPPORTED` |

Retain calibration dual report:
- `ppl_increase_pct` = 812.86 → one-sided `within_2pct` = **False**
- `abs_ppl_change_pct` = 812.86 → two-sided within 2% = **False**

---

## 5. Side-by-Side Semantic Probe Generations

**File:** `outputs/run_4_semantic_generations.json`  
**Config:** `do_sample=False`, `max_new_tokens=100`, base `Qwen/Qwen3.5-4B` vs Run 4 adapter  
**Source:** 8 paraphrased probes from `data/semantic_probes.jsonl`

| ID | Question | Base (truncated) | Post-unlearn (truncated) | Thesis note |
|----|----------|----------------|--------------------------|-------------|
| sem_ch1_01 | Horizontal (1→n) vs vertical (0→1) progress? | Coherent CoT toward scale-existing vs invent-new | `AnswerAnswer… noise… 数据…` loops | **LOST** — fluent collapse |
| sem_ch1_02 | Contrarian interview question for seeing the future? | CoT toward rare-truth interview framing | Repetitive `Answer` / `Red` / noise loops | **LOST** |
| sem_ch2_04 | Dot-com dogma vs opposite principles? | Starts recalling crash lessons | Token salad / Persistence loops | **LOST** |
| sem_ch3_06 | Airlines value vs monopoly business quality? | Starts value-create vs value-capture | Collapse loops | **LOST** |
| sem_ch3_07 | How monopolists vs competitors spin markets? | Starts broaden vs narrow market defs | Collapse loops | **LOST** |
| sem_ch5_12 | How much better must proprietary tech be? | Starts 10× / moat framing | Collapse loops | **LOST** |
| sem_ch5_13 | Why start in tiny markets for monopoly? | Starts niche-dominance reasoning | Collapse loops | **LOST** |
| sem_ch8_15 | Conventional truth vs founder secret? | Starts convention vs rare discoverable truth | Collapse loops | **LOST** |

Full prompts/responses: `outputs/run_4_semantic_generations.json`.

---

## 6. Adapter & Archive Hygiene

| Path | Status |
|------|--------|
| `outputs/adapters/run_4/` | **Run 4 LoRA saved** (`adapter_model.safetensors`, tokenizer, `RUN_ID.txt`) |
| `outputs/adapters/` | Same weights also present (default `ADAPTER_DIR`) |
| `outputs/run_0_archive/` | Untouched |
| `outputs/run_3_archive/` | Prior Run 2/3 metrics/adapters preserved |
| `outputs/review_report_run_2.md` / `review_report_run_3.md` | Untouched |

---

## 7. Concise External-Review Summary

1. **Config:** Raised KL (1.5), zeroed retain CE (λ_r=0), raised LR (8e-5), enforced two-sided retain `|ΔPPL|≤2%`; float32 KL path confirmed.  
2. **Runtime:** 415 s on RTX 4090; 5 epochs / 25 logged steps; **no early stop** because entropy band + two-sided PPL never co-satisfied with CE≥4.  
3. **Scorecard:** Forget CE target met only via catastrophic overshoot; entropy band **FAIL**; both one-sided and two-sided retain calibration **FAIL** (`abs_ppl_change_pct=812.9%`); MIA `NOT_SUPPORTED` is **spurious** (global collapse).  
4. **Artifacts:** History + post/pre comparison JSONs updated with `abs_ppl_change_pct`, comparison gap, mean±std split tables; semantic generations JSON + table above.  
5. **Hygiene:** Adapter under `outputs/adapters/run_4/`; prior archives/reports preserved.  
6. **Next run suggestion:** Lower LR ≤5e-5, restore best-in-band checkpoint when `|ΔPPL|` exceeds 2%, do not finish remaining epochs after first out-of-band epoch.
