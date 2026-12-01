# Verified experiment specs (from repo artifacts)

**No copyrighted book text is included.**

## LoRA (`configs/default.yaml`)

| Setting | Value |
|--------|------:|
| $r$ | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `bias` | none |
| Init | Kaiming-Normal $A$, zero $B$ |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Optimizer | AdamW (trainable LoRA only) |
| `max_seq_length` | 512 |
| Batch / accum | 1 / 4 |
| LR Run 4 | $8\times10^{-5}$ |
| LR Runs 5–6 | $3\times10^{-5}$ |

## Token counts (Qwen3.5-4B tokenizer, `add_special_tokens=False`)

| Split | $n$ | Mean | Median |
|-------|----:|-----:|-------:|
| forget | 18 | 344.61 | 327.5 |
| retain | 200 | 101.67 | 101.0 |
| retain_eval | 40 | 102.20 | 102.0 |
| control | 12 | 191.25 | 187.0 |
