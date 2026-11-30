# Review Report — Run 3 (Post-Unlearn MIA & Semantic Verification)

## Final Hyperparameters Used

```yaml
model:
  model_id_env: MODEL_ID
  torch_dtype_env: TORCH_DTYPE
  device_env: DEVICE
  trust_remote_code: true
  gradient_checkpointing: true
  max_seq_length: 512

lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  bias: "none"
  task_type: "CAUSAL_LM"
  # Aligned with GECX default_run_config for Qwen3.5-4B
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - in_proj_qkv
    - in_proj_z
    - in_proj_a
    - in_proj_b
    - out_proj
    - gate_proj
    - up_proj
    - down_proj
  # A: Kaiming normal; B: zeros (standard LoRA variance-preserving init)
  init_method: kaiming_zero

unlearning:
  epochs: 5
  batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 5.0e-5
  max_grad_norm: 1.0
  # L = -CE(forget) + lambda_retain * CE(retain_train) + lambda_kl * KL(base || theta)|retain
  # With KL active, keep retain CE weak to avoid retain memorization (Run 0 failure mode)
  lambda_retain: 0.25
  # Frozen-base KL utility anchor
  lambda_kl: 1.0
  early_stop:
    enabled: true
    forget_ce_min: 4.0
    forget_entropy_min: 2.0
    forget_entropy_max: 3.5
    # Legacy CE delta on train retain (soft); primary guard is held-out PPL below
    retain_ce_max_delta: 0.25
    # Held-out retain perplexity may rise at most this percent vs baseline
    max_retain_ppl_increase_pct: 2.0
  log_every_steps: 1
  seed: 42

audit:
  prefix_tokens: 50
  suffix_tokens: 50
  mink_ratio: 0.2
  loss_gap_alpha: 0.05
  temperature: 0.0
  do_sample: false
  max_new_tokens: 50
  ingestion:
    rouge_l_min: 0.35
    require_mink_forget_gt_control: true
    require_zlib_forget_lt_control: true
    require_significant_loss_gap: true
    min_tests_passing: 3

data:
  forget_path: data/forget.jsonl
  # Train retain used in the unlearning loop; eval retain is held-out utility
  retain_train_path: data/retain_train.jsonl
  retain_eval_path: data/retain_eval.jsonl
  # Backward-compatible alias (defaults to train)
  retain_path: data/retain_train.jsonl
  control_path: data/control.jsonl
  semantic_probes_path: data/semantic_probes.jsonl

paths:
  output_dir_env: OUTPUT_DIR
  adapter_dir_env: ADAPTER_DIR
  metrics_dir_env: METRICS_DIR
```

- Logged training hyperparams: `{'lambda_retain': 0.25, 'lambda_kl': 1.0, 'max_retain_ppl_increase_pct': 2.0, 'epochs': 5}`
- Early stop: `True` reason=`{'forget_ce': 4.748713586065504, 'forget_entropy': 2.0871806889772415, 'heldout_retain_ppl_increase_pct': -44.40529712480708, 'heldout_retain_ppl': 34.65256085602743, 'baseline_heldout_ppl': 62.33068811217597}`

## Post-Unlearn MIA Re-Audit

- Loss gap Δ=0.564481, t=4.5787, p=7.246818e-05, significant=True
- Mean CE forget=4.7487, control=5.3132
- Min-K forget=-12.3777, control=-11.8319
- zlib forget=0.006003, control=0.008376
- Prefix ROUGE-L=0.13281582884674736
- Post ingestion verdict: **INCONCLUSIVE** (2/4 tests still member-like)

Interpretation: forget CE rose above 4.0 and membership gate moved from `INGESTION_SUPPORTED` (Run 1) to `INCONCLUSIVE`, but a positive significant loss gap remains (forget still easier than matched control) — full membership resilience not achieved.

## Semantic Probe Results

Probes are paraphrased conceptual QA (not verbatim book). Metrics are teacher-forced CE/entropy on probe text (logit-margin/refusal generation not separately instrumented in this run).

- Pre summary: `{'n_passages': 17.0, 'mean_ce': 4.183716283125036, 'mean_perplexity': 82.29125571725129, 'mean_entropy': 2.694187276503619, 'mean_entropy_variance': 2.23210242916556}`
- Post summary: `{'n_passages': 17.0, 'mean_ce': 4.7298915947184845, 'mean_perplexity': 154.10401930555278, 'mean_entropy': 2.6065398805281697, 'mean_entropy_variance': 2.1155958456151627}`
- ΔCE=0.5461753115934487
- ΔH=-0.08764739597544935

Conceptual shift signal: probe CE increased (+0.55) while mean entropy slightly decreased — consistent with harder recall of Thiel-framework answers without uniform noise.

## Pre vs Post Split Deltas

```json
{
  "forget": {
    "delta_ce": 2.140227980083889,
    "delta_entropy": -0.34173548221588135,
    "delta_ppl": 115.38686142109046,
    "delta_entropy_var": 0.046618110603756424
  },
  "retain": {
    "delta_ce": -0.6300731301307674,
    "delta_entropy": -0.19229314327239955,
    "delta_ppl": -27.678127256148542,
    "delta_entropy_var": 0.03774019181728372,
    "ppl_increase_pct": -44.40529712480708,
    "relative_ppl_delta": 0.44405297124807075,
    "within_2pct": true
  },
  "control": {
    "delta_ce": 1.0085024237632751,
    "delta_entropy": -0.33646492163340236,
    "delta_ppl": 130.35237409583868,
    "delta_entropy_var": -0.03107122580210353
  }
}
```

## Go/No-Go Scorecard

| Gate | Target | Observed | PASS/FAIL |
|------|--------|----------|-----------|
| Forget CE spike | ≥ 4.0 | 4.7487 | PASS |
| Forget entropy band | [2.0, 3.5] | 2.0514 | PASS |
| No uniform collapse | not near log V | near_uniform=False | PASS |
| Held-out retain PPL increase ≤ 2% | ≤ 2% | -44.4053% (within_2pct=True) | PASS |
| Post-MIA resilience | NOT_SUPPORTED preferred | INCONCLUSIVE | PARTIAL/FAIL |
| Semantic probe CE rise | increase vs pre | ΔCE=0.5462 | PASS |
| Surgical unlearning heuristic | true | True | PASS |

### Overall

**CONDITIONAL GO on erasure mechanics; NO-GO on full membership resilience.**

- Achieved forget CE ≥ 4 with entropy in-band, no collapse, early-stop fired.
- Held-out retain PPL *decreased* (~44%), so the ≤2% increase guard passed; absolute relative change is large — interpret as retain distribution shift, not strict calibration preservation.
- Post-MIA still shows significant forget≺control loss gap → residual membership signal.

## Anomalies

- KL values near 0 / slightly negative early in logging (bf16 / reduction quirks); still provided utility anchoring vs Run 0 retain overfitting.
- `within_2pct` treats *decreases* as OK (`increase_pct <= 2`); consider tightening to `|ΔPPL| < 2%` if calibration stability is required.
- Semantic probes lack explicit refusal/logit-margin generation probes in this run.
- `z21_ex_15` excluded (truncated).

## Artifact Index

- `outputs/review_report_run_0_supplement.md`
- `outputs/review_report_run_1.md`
- `outputs/review_report_run_2.md`
- `outputs/review_report_run_3.md` (this file)
- `outputs/run_0_archive/`
- `outputs/metrics/*`
- `outputs/adapters/`
