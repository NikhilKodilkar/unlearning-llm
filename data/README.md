# Datasets

| File | Role |
|------|------|
| `forget.jsonl` | \(\mathcal{D}_f\) — Zero to One authorized excerpts |
| `retain_train.jsonl` | \(\mathcal{D}_r^{\mathrm{train}}\) — utility anchor during unlearning (200) |
| `retain_eval.jsonl` | \(\mathcal{D}_r^{\mathrm{eval}}\) — held-out retain for true ΔPPL (40) |
| `retain.jsonl` | Alias of train retain (backward compatible) |
| `control.jsonl` | \(\mathcal{D}_c\) — style-matched non-member business essays |
| `semantic_probes.jsonl` | Paraphrased conceptual QA for Ch. 1–5, 8 theses |
| `excerpts_catalog.jsonl` | Raw pasted excerpt catalog |

Regenerate expanded retain/control/probes:

```powershell
python scripts\build_iteration2_datasets.py
```

## Schema (one JSON object per line)

```json
{
  "id": "unique_id",
  "split": "forget|retain_train|retain_eval|control|semantic",
  "chapter": "1|2|…|retain|control|semantic",
  "text": "passage text…",
  "source": "optional",
  "notes": "optional"
}
```
