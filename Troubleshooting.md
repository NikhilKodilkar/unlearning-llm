# Troubleshooting

## CUDA / VRAM

- **OOM on Qwen3.5-4B**: Lower `unlearning.batch_size` to 1, raise `gradient_accumulation_steps`, ensure `gradient_checkpointing: true`, use `TORCH_DTYPE=bfloat16`, and keep LoRA `r` modest (8–16).
- **OOM with KL teacher**: `lambda_kl > 0` loads a second frozen base (~2× weights). If VRAM spikes, temporarily set `lambda_kl: 0` or use `--no-kl-teacher` only for debugging; prefer keeping KL for utility.
- **Paging file too small (os error 1455) when comparing multiple adapters**: Do not load base + several adapted copies at once. Generate sequentially (one model → unload/`torch.cuda.empty_cache()` → next), as in `scripts/qualitative_three_way_run5.py`.
- **bf16 not supported**: Set `TORCH_DTYPE=float16` in `.env` (older GPUs).
- **DEVICE=cuda but no GPU**: Script will error; set `DEVICE=cpu` only for smoke tests (very slow).

## Hugging Face model download

- **401 / gated model**: Set `HF_TOKEN` in `.env` and accept the model license on Hugging Face.
- **Slow first run**: Weights download into the HF cache; subsequent runs reuse it.

## Dataset / audit

- **Passages skipped in prefix-completion**: Text must tokenize to at least `prefix_tokens + suffix_tokens` (default 100). Lengthen forget passages.
- **No significant loss gap on scaffold paraphrases**: Expected. The shipped `forget.jsonl` uses conceptual paraphrases, not verbatim book text. Real membership evidence requires your own legally obtained excerpts that the base model actually memorized.
- **JSONL parse errors**: Each line must be one JSON object with `id`, `split`, `chapter`, `text`.

## Unlearning dynamics

- **Retain CE spikes / capability collapse**: Increase `lambda_retain`, lower `learning_rate`, or enable KL with `--with-kl-teacher` and `lambda_kl > 0` (needs more VRAM).
- **Forget CE never rises**: Raise LR slightly, train more epochs, or confirm LoRA target modules match the Qwen architecture names.
- **Entropy near log(V)**: Uniform collapse — stop, restore adapter checkpoint, strengthen retain term.

## Imports

- Run scripts from the repo root, or install editable: `pip install -e .`
- Scripts add `src/` to `sys.path` automatically.
