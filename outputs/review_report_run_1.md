# Review Report — Run 1 (Calibration & Control Upgrade)

No unlearning trained in this run. Gate: stop if loss gap ≈ 0 — **not triggered**.

## Dataset Summary

- forget: 18 (Zero to One authorized excerpts; `z21_ex_15` excluded)
- retain_train: 200 (synthetic general/econ/reasoning/tech/hist; source=`synthetic-general-knowledge`)
- retain_eval: 40 (held-out same generator family)
- control: 12 (style-matched non-member business essays; source=`synthetic-style-matched-business`)
- semantic_probes: 17 (paraphrased conceptual QA Ch.1–5,8)

## Pre-Unlearning Audit (`existence_audit.json`)

- Welch loss gap Δ=1.696207, t=21.1216, p=5.643403e-19, significant=True
- Mean CE forget=2.6085, control=4.3047
- Min-K% forget=-7.1108, control=-9.8443
- zlib ratio forget=0.003394, control=0.006793
- Prefix ROUGE-L mean=0.1593
- Ingestion verdict: **INGESTION_SUPPORTED** (3/4)

## Baseline Metrics (`baseline_metrics.json`)

### forget
- CE mean=2.6085 std=0.2658 (summary mean=2.6085)
- PPL mean=14.0609 std=3.6975 (summary mean=14.0609)
- H mean=2.3932 std=0.1966 (summary mean=2.3932)
- σ²_H mean=2.0480 std=0.2604 (summary mean=2.0480)

### retain
- CE mean=4.0814 std=0.3182 (summary mean=4.0814)
- PPL mean=62.3307 std=20.3178 (summary mean=62.3307)
- H mean=2.9584 std=0.2418 (summary mean=2.9584)
- σ²_H mean=2.6053 std=0.2306 (summary mean=2.6053)

### control
- CE mean=4.3047 std=0.1588 (summary mean=4.3047)
- PPL mean=74.9788 std=11.8106 (summary mean=74.9788)
- H mean=3.0657 std=0.1714 (summary mean=3.0657)
- σ²_H mean=2.3593 std=0.1379 (summary mean=2.3593)

### semantic_probes
- summary: `{'n_passages': 17.0, 'mean_ce': 4.183716283125036, 'mean_perplexity': 82.29125571725129, 'mean_entropy': 2.694187276503619, 'mean_entropy_variance': 2.23210242916556}`

### Baseline embedded MIA suite
- verdict: `INGESTION_SUPPORTED`

## Go / No-Go for Run 2

| Gate | Result |
|------|--------|
| Loss gap not collapsed | **PASS** (Δ=1.696, p=5.64e-19) |
| Proceed to KL-anchored unlearning | **GO** |
