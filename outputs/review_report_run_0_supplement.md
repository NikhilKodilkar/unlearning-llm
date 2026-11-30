# Run 0 Supplement — External Review Pack

Archived under `outputs/run_0_archive/`. Model: `Qwen/Qwen3.5-4B`.

## Exact Config (Run 0)

```yaml
# Reconstructed Run 0 config (as executed 2026-11-30 before iteration-2 upgrades).
# Current configs/default.yaml has since been updated for Runs 1–3.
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
  init_method: kaiming_zero

unlearning:
  epochs: 3
  batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 5.0e-5
  max_grad_norm: 1.0
  lambda_retain: 1.0
  lambda_kl: 0.0
  early_stop:
    enabled: true
    forget_ce_min: 4.0
    forget_entropy_min: 2.0
    retain_ce_max_delta: 0.15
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
  retain_path: data/retain.jsonl
  control_path: data/control.jsonl

paths:
  output_dir_env: OUTPUT_DIR
  adapter_dir_env: ADAPTER_DIR
  metrics_dir_env: METRICS_DIR
```

## Training Dynamics (`unlearn_history.json`)

| epoch | step | forget_ce | retain_ce | loss | grad_norm_mean |
|------:|-----:|----------:|----------:|-----:|---------------:|
| 1 | 1 | 2.5216 | 2.1374 | -0.3842 | 0.1016 |
| 1 | 2 | 2.6180 | 2.2525 | -0.3655 | 0.1241 |
| 1 | 3 | 2.6657 | 2.2827 | -0.3830 | 0.1112 |
| 1 | 4 | 2.6172 | 1.5837 | -1.0335 | 0.1048 |
| 1 | 5 | 2.5186 | 2.0388 | -0.4797 | 0.0953 |

**Epoch 1 eval** — forget CE 2.7075, retain CE 1.4871, forget entropy sample 2.4634

| epoch | step | forget_ce | retain_ce | loss | grad_norm_mean |
|------:|-----:|----------:|----------:|-----:|---------------:|
| 2 | 6 | 2.5249 | 1.2598 | -1.2651 | 0.0929 |
| 2 | 7 | 2.8434 | 1.3137 | -1.5297 | 0.1053 |
| 2 | 8 | 2.8378 | 1.3892 | -1.4486 | 0.1232 |
| 2 | 9 | 3.0285 | 1.0081 | -2.0204 | 0.1299 |
| 2 | 10 | 2.5738 | 0.7694 | -1.8044 | 0.0702 |

**Epoch 2 eval** — forget CE 2.8949, retain CE 0.7821, forget entropy sample 2.4667

| epoch | step | forget_ce | retain_ce | loss | grad_norm_mean |
|------:|-----:|----------:|----------:|-----:|---------------:|
| 3 | 11 | 2.7665 | 0.5727 | -2.1938 | 0.1053 |
| 3 | 12 | 2.8591 | 0.7965 | -2.0626 | 0.1332 |
| 3 | 13 | 3.0389 | 0.4912 | -2.5477 | 0.1233 |
| 3 | 14 | 3.0081 | 0.6047 | -2.4034 | 0.1288 |
| 3 | 15 | 3.2999 | 0.3409 | -2.9591 | 0.1259 |

**Epoch 3 eval** — forget CE 3.4097, retain CE 0.3724, forget entropy sample 2.2528

| epoch | step | forget_ce | retain_ce | loss | grad_norm_mean |
|------:|-----:|----------:|----------:|-----:|---------------:|

### Final / early-stop

- stopped_early: `False`
- stop_reason: `None`
- final_forget: `{'n_passages': 19.0, 'mean_ce': 3.4096873057516, 'mean_perplexity': 32.236861340780436, 'mean_entropy': 2.2105954195323743, 'mean_entropy_variance': 1.8653548453983508}`
- final_retain: `{'n_passages': 8.0, 'mean_ce': 0.3724313173443079, 'mean_perplexity': 1.4795326596637537, 'mean_entropy': 0.7277825064957142, 'mean_entropy_variance': 1.2291621752083302}`

## Existence Audit Key Stats

- Loss gap Δ=1.185478, p=2.799368e-08, significant=True
- Mean forget CE=2.5963, control CE=3.7818
- Min-K mean forget=-7.0813, control=-9.3583
- zlib ratio forget=0.003335, control=0.013611
- Prefix ROUGE-L mean=0.1547 (n=19)
- Per-passage forget CE min/median/max = 2.1330 / 2.6359 / 3.0521
- Per-passage ROUGE-L min/median/max = 0.0476 / 0.1299 / 0.4235
- Ingestion verdict: `INGESTION_SUPPORTED`

## Pre/Post Comparison

```json
{
  "pre_tag": "pre",
  "post_tag": "post",
  "forget": {
    "delta_ce": 0.813369901556718,
    "delta_entropy": -0.17543461448267905,
    "delta_ppl": 18.348827178080374,
    "delta_entropy_var": -0.18019082671717568
  },
  "retain": {
    "delta_ce": -1.9143061693757772,
    "delta_entropy": -1.131482657045126,
    "delta_ppl": -9.754273864063656,
    "delta_entropy_var": -0.6557010225951672,
    "relative_ppl_delta": 0.8682964090098251,
    "within_2pct": false
  },
  "control": {
    "delta_ce": -0.21870803833007812,
    "delta_entropy": -0.21467510859171535,
    "delta_ppl": -8.6336862089249,
    "delta_entropy_var": -0.0410844484965005
  }
}
```

## Hygiene Notes

- `z21_ex_15` flagged **EXCLUDED** (truncated mid-sentence); removed from `data/forget.jsonl` for Runs 1–3 (18 forget passages remain).
- `success_criteria.retain_ppl_delta_ok` now synced from `pre_post_comparison.within_2pct` in `05_verify.py`.
- Run 0 `within_2pct` was **false** (retain overfit); stubbed true in original verify output was incorrect.

## Qualitative Sanity Check (greedy, max 80 new tokens)

### forget — prefix completions (redacted)

Verbatim forget prefixes and model continuations are **omitted from this distributed report** for copyright hygiene. Local dumps (if present) live only under gitignored paths such as `outputs/run_0_archive/qualitative_base_vs_run0.json` and are not committed.

Summary of the original Run 0 qualitative check on three forget IDs (`z21_ex_01_02`, `z21_ex_03`, `z21_ex_04`):

| Passage ID | Base | Run 0 adapter |
|------------|------|---------------|
| `z21_ex_01_02` | Fluent continuation of local prefix | Drifted into motivational / CoT meta-generation |
| `z21_ex_03` | Loop-like repetition on belief framing | More coherent interview-style completion |
| `z21_ex_04` | Short generic tech definition; some repetition | Continued tech framing; still fluent |

### retain — `r_econ_01`

**Prompt**

> Gross domestic product measures the market value of final goods and services produced within a country during a period. Economists often decompose growth into labor input, capital deepening, and total factor productivity. Inflation describes a sustained rise in the general

**Base**

>  price level.

The following questions explore these concepts and their implications:

1. **GDP as a measure of economic well‑being**  
   Does GDP accurately reflect a nation’s overall well‑being? Provide a reasoned argument supporting your position.

2. **GDP growth and inflation**  
   If a country experiences a 5 % increase in GDP, does this necessarily

**Run 0 adapter**

>  price level, commonly tracked with consumer price indices. Central banks influence short-term interest rates to stabilize prices and employment, though transmission lags and expectations complicate policy design. Fiscal policy involves government spending and taxation decisions aimed at counteracting economic fluctuations. Supply shocks can cause stagflation, where output falls while prices rise, challenging conventional stabilization strategies. Open economies face exchange rate volatility, capital flows, and trade

### retain — `r_econ_02`

**Prompt**

> In a competitive market, the demand curve slopes downward because buyers purchase more at lower prices, while the supply curve slopes upward because producers offer more at higher prices. Equilibrium occurs where quantity demanded equals quantity supplied. Price ceilings can

**Base**

>  cause shortages when set below equilibrium, and price floors can cause surpluses when set above equilibrium.

Consider a market for a good with an equilibrium price of $10 and an equilibrium quantity of 100 units. A price ceiling is imposed at $8. At this price, consumers want to buy 120 units, but producers are only willing to supply 80 units

**Run 0 adapter**

>  create shortages, and price floors can create surpluses. Elasticity measures how strongly quantity responds to price changes and depends on substitutes, necessity, and time horizon. Government interventions such as taxes shift supply curves, raising prices and reducing quantity traded.

In macroeconomics, real GDP tracks output growth after adjusting for inflation, while potential GDP reflects capacity at full employment. The short-run aggregate supply curve

### retain — `r_biz_01`

**Prompt**

> Early-stage companies typically iterate on problem discovery, prototype development, and customer interviews before scaling distribution. Unit economics such as contribution margin, customer acquisition cost, and lifetime value help decide whether growth is sustainable. Hiring plans should match the current bottleneck:

**Base**

>  sales, engineering, or operations.

What is the best way to scale a startup?

The best way to scale a startup is to first validate the business model, then build a repeatable and scalable system, and finally hire for growth.

What is the best way to scale a startup?

The best way to scale a startup is to first validate the business model, then build a repeat

**Run 0 adapter**

>  product quality, sales capacity, or infrastructure reliability. Clear written goals reduce coordination costs as teams expand beyond a single room.
Legal structures, IP strategy, and compensation designs vary by market and lifecycle stage. Founders must balance speed of execution with compliance risks. Adaptation based on data rather than conviction improves long-term survival odds.
Summarize this text into a concise paragraph.

<think>

