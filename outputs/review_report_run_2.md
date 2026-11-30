# Review Report — Run 2 (KL-Anchored LoRA Unlearning)

## Hyperparameters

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

- Result hyperparams: `{'lambda_retain': 0.25, 'lambda_kl': 1.0, 'max_retain_ppl_increase_pct': 2.0, 'epochs': 5}`
- stopped_early: `True`
- stop_reason: `{'forget_ce': 4.748713586065504, 'forget_entropy': 2.0871806889772415, 'heldout_retain_ppl_increase_pct': -44.40529712480708, 'heldout_retain_ppl': 34.65256085602743, 'baseline_heldout_ppl': 62.33068811217597}`

## Training Trajectory

| epoch | step | forget_ce | retain_ce | kl | loss | grad_mean | grad_groups |
|------:|-----:|----------:|----------:|---:|-----:|----------:|-------------|
| 1 | 1 | 2.5986 | 4.0368 | -0.0000 | -1.5894 | 0.0468 | full_attention:0.049, gated_deltanet_linear_attn:0.032, mlp:0.065 |
| 1 | 2 | 2.6710 | 4.0306 | 0.0032 | -1.6602 | 0.0572 | full_attention:0.054, gated_deltanet_linear_attn:0.041, mlp:0.078 |
| 1 | 3 | 2.5928 | 3.8768 | 0.0092 | -1.6144 | 0.0518 | full_attention:0.051, gated_deltanet_linear_attn:0.034, mlp:0.074 |
| 1 | 4 | 2.8032 | 3.9299 | 0.0144 | -1.8064 | 0.0742 | full_attention:0.085, gated_deltanet_linear_attn:0.055, mlp:0.095 |
| 1 | 5 | 2.5407 | 3.6083 | 0.0205 | -1.6181 | 0.0327 | full_attention:0.035, gated_deltanet_linear_attn:0.022, mlp:0.045 |

**Epoch 1 eval** forget_ce=2.8161, heldout_retain_ppl=42.8560, heldout_ppl_increase_pct=-31.2441, forget_H≈2.4262

| epoch | step | forget_ce | retain_ce | kl | loss | grad_mean | grad_groups |
|------:|-----:|----------:|----------:|---:|-----:|----------:|-------------|
| 2 | 6 | 2.9216 | 3.5717 | 0.0582 | -1.9705 | 0.0625 | full_attention:0.068, gated_deltanet_linear_attn:0.045, mlp:0.082 |
| 2 | 7 | 2.7847 | 3.4709 | 0.0311 | -1.8859 | 0.0603 | full_attention:0.063, gated_deltanet_linear_attn:0.041, mlp:0.083 |
| 2 | 8 | 2.8428 | 3.4001 | 0.0651 | -1.9277 | 0.0694 | full_attention:0.072, gated_deltanet_linear_attn:0.050, mlp:0.093 |
| 2 | 9 | 3.0622 | 3.2584 | 0.0762 | -2.1714 | 0.0792 | full_attention:0.085, gated_deltanet_linear_attn:0.060, mlp:0.101 |
| 2 | 10 | 2.9909 | 3.2971 | 0.0450 | -2.1216 | 0.0415 | full_attention:0.047, gated_deltanet_linear_attn:0.029, mlp:0.055 |

**Epoch 2 eval** forget_ce=3.1898, heldout_retain_ppl=34.8005, heldout_ppl_increase_pct=-44.1679, forget_H≈2.3897

| epoch | step | forget_ce | retain_ce | kl | loss | grad_mean | grad_groups |
|------:|-----:|----------:|----------:|---:|-----:|----------:|-------------|
| 3 | 11 | 3.1310 | 3.0786 | 0.0628 | -2.2985 | 0.1307 | full_attention:0.157, gated_deltanet_linear_attn:0.105, mlp:0.155 |
| 3 | 12 | 3.2284 | 3.2035 | 0.0625 | -2.3650 | 0.1652 | full_attention:0.203, gated_deltanet_linear_attn:0.130, mlp:0.196 |
| 3 | 13 | 3.7171 | 3.2343 | 0.1059 | -2.8026 | 0.1472 | full_attention:0.172, gated_deltanet_linear_attn:0.113, mlp:0.182 |
| 3 | 14 | 3.7755 | 2.9589 | 0.0972 | -2.9386 | 0.2932 | full_attention:0.357, gated_deltanet_linear_attn:0.226, mlp:0.356 |
| 3 | 15 | 3.8545 | 2.9702 | 0.1159 | -2.9960 | 0.2208 | full_attention:0.248, gated_deltanet_linear_attn:0.185, mlp:0.256 |

**Epoch 3 eval** forget_ce=4.7487, heldout_retain_ppl=34.6526, heldout_ppl_increase_pct=-44.4053, forget_H≈2.0872

| epoch | step | forget_ce | retain_ce | kl | loss | grad_mean | grad_groups |
|------:|-----:|----------:|----------:|---:|-----:|----------:|-------------|

## Final Metrics

- final_forget: `{'n_passages': 18.0, 'mean_ce': 4.748713586065504, 'mean_perplexity': 129.44780532832888, 'mean_entropy': 2.051425986819797, 'mean_entropy_variance': 2.0946096314324274}`
- final_retain_eval: `{'n_passages': 40.0, 'mean_ce': 3.45128989815712, 'mean_perplexity': 34.65256085602743, 'mean_entropy': 2.7661429762840273, 'mean_entropy_variance': 2.6430448293685913}`
- baseline_retain_eval: `{'n_passages': 40.0, 'mean_ce': 4.081363028287887, 'mean_perplexity': 62.33068811217597, 'mean_entropy': 2.958436119556427, 'mean_entropy_variance': 2.6053046375513076}`

## Module-Group Gradient Norms

See `grad_norms_by_group` columns above (`gated_deltanet_linear_attn` / `full_attention` / `mlp` / `other`).

## Notes

- Early stop triggered when forget CE ≥ 4.0, entropy in band, and held-out retain PPL increase ≤ 2%.
- In this run held-out retain PPL decreased vs baseline (negative increase %), so the retain guardrail passed while forget CE crossed target.
