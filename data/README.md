# Datasets

**IP hygiene:** Raw *Zero to One* excerpts are **not** distributed in this repository. Supply your own legally obtained forget corpus locally as `data/forget.jsonl` (gitignored). Tracked files below are synthetic, paraphrased, or general-domain only.

| File | Role | Tracked? |
|------|------|----------|
| `schema_example.jsonl` | Synthetic schema template for forget/retain/control/semantic | Yes |
| `forget.jsonl` | \(\mathcal{D}_f\) — local forget excerpts (user-supplied) | **No** (gitignored) |
| `excerpts_catalog.jsonl` / `EXCERPTS_CATALOG.md` | Local excerpt catalog | **No** (gitignored) |
| `forget.scaffolds.jsonl.bak` | Paraphrase scaffolds (no verbatim book prose) | Yes |
| `retain_train.jsonl` | \(\mathcal{D}_r^{\mathrm{train}}\) — utility anchor (200) | Yes |
| `retain_eval.jsonl` | \(\mathcal{D}_r^{\mathrm{eval}}\) — held-out retain ΔPPL (40) | Yes |
| `retain.jsonl` | Alias of train retain (backward compatible) | Yes |
| `control.jsonl` | \(\mathcal{D}_c\) — style-matched non-member business essays | Yes |
| `semantic_probes.jsonl` | Paraphrased conceptual QA probes | Yes |
| `reworded_z21_questions.json` | Paraphrased question list (no book prose) | Yes |
| `processed/forget_qa_train.jsonl` | 36 paraphrased NPO/redirect QA pairs | Yes |
| `processed/forget_qa_eval.jsonl` | 12 held-out conceptual leak probes | Yes |
| `processed/generic_business_controls.jsonl` | 10 generic business false-refusal controls | Yes |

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

See `schema_example.jsonl` for complete synthetic examples.
