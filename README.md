# Unlearning for LLMs

End-to-end **targeted machine unlearning** pipeline for open-weights models (Qwen family), aimed at surgically reducing recall of copyrighted IP concepts (scaffold: *Zero to One* themes) while preserving general capability on a retain set.

## What this implements

1. **Membership / existence audit** — prefix-completion ROUGE-L, forget-vs-control CE loss gap (t-test), Min-K% Prob MIA, zlib-normalized NLL
2. **Distribution metrics** — token CE, Shannon entropy, entropy variance, collapse guardrails
3. **LoRA unlearning** — Kaiming-Normal `A` / Zero `B` init; gradient ascent on forget CE + retain CE (optional retain KL)
4. **Post verification** — re-measure splits, success criteria, pre/post comparison JSON

## Important data note

`data/forget.jsonl` ships **conceptual paraphrases** for pipeline testing — not verbatim copyrighted book text.

**Mathematical book-ingestion proof** happens in `scripts/02_audit_existence.py`. It emits `ingestion_verdict` (`INGESTION_SUPPORTED` / `INCONCLUSIVE` / `NOT_SUPPORTED`) from four white-box tests (loss gap, Min-K%, zlib ratio, prefix ROUGE-L). That verdict only supports a *Zero to One* claim after you replace the forget set with **legally obtained** short excerpts and re-run `02`. Until then, treat a positive verdict as evidence about the scaffolds only.

## Setup (Windows / PowerShell)

```powershell
cd D:\projects\unlearning-for-llms
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
```

Edit `.env` for `MODEL_ID`, `TORCH_DTYPE`, and optional `HF_TOKEN`. Hyperparameters live in `configs/default.yaml`.

**Target hardware:** RTX 4090 24 GB (or similar). Default model: `Qwen/Qwen3.5-4B` (same base as the GECX fine-tuning project).

## Workflow (iteration 2)

```powershell
python scripts\build_iteration2_datasets.py   # retain_train/eval, matched controls, semantic probes
python scripts\01_env_check.py
python scripts\02_audit_existence.py
python scripts\03_baseline_metrics.py
python scripts\04_unlearn.py                  # loads frozen KL teacher when lambda_kl > 0
python scripts\05_verify.py                  # full post MIA + semantic probe deltas
```

Defaults: `lambda_kl=1.0`, held-out retain ΔPPL guard `max_retain_ppl_increase_pct: 2.0`, early-stop requires forget CE ≥ 4 with entropy in [2.0, 3.5] and held-out retain PPL within 2%.

Artifacts:

| Path | Contents |
|------|----------|
| `outputs/metrics/existence_audit.json` | Pre-unlearning MIA / loss-gap / ROUGE |
| `outputs/metrics/baseline_metrics.json` | Pre CE / entropy / variance |
| `outputs/adapters/` | Trained LoRA adapter |
| `outputs/metrics/unlearn_history.json` | Step losses + grad norms |
| `outputs/metrics/post_unlearn_metrics.json` | Post metrics + criteria |
| `outputs/metrics/pre_post_comparison.json` | Deltas |

## Objective (training)

\[
\mathcal{L} = -\mathcal{L}_{CE}(\mathcal{D}_f) + \lambda_r \mathcal{L}_{CE}(\mathcal{D}_r) + \lambda_{KL} \mathrm{KL}(\pi_{\text{base}}\|\pi_{\theta})|_{\mathcal{D}_r}
\]

Early stop when forget CE / entropy cross targets while retain CE stays near baseline (`configs/default.yaml` → `unlearning.early_stop`).

## Project layout

```
configs/default.yaml
data/{forget,retain,control}.jsonl
src/unlearning/
  config.py, datasets.py, metrics.py, mia.py, audit.py
  model_utils.py, lora_init.py, unlearn.py, verify.py
scripts/01_*.py … 05_*.py
```

## Success thresholds (from blueprint)

| Split | Metric | Target post-unlearn |
|-------|--------|---------------------|
| Forget | mean CE | ≥ ~4.0–5.0 |
| Forget | mean entropy | ~2.0–3.5 nats (not ~log V) |
| Retain | perplexity | Δ PPL < ~2% vs baseline |

See `Troubleshooting.md` for OOM, HF auth, and collapse symptoms.

## Repo notes

- .env is not committed (use .env.example).
- LoRA adapter weights under outputs/adapters/ are gitignored (exceed GitHub size limits); keep them locally or use Git LFS if you need to share them.
- Review reports and metrics JSON under outputs/ are included.
