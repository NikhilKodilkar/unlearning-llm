"""Compile excerpts_catalog.jsonl into data/forget.jsonl for unlearning/audit."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "excerpts_catalog.jsonl"
OUT = ROOT / "data" / "forget.jsonl"
BACKUP = ROOT / "data" / "forget.scaffolds.jsonl.bak"


def main() -> None:
    rows = []
    for line in CATALOG.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["n"]))

    # Merge short Ch.1 openers (#1+#2) into one stronger passage for prefix probes
    merged: list[dict] = []
    skip_ids = set()
    by_id = {r["id"]: r for r in rows}
    if "z21_ex_01" in by_id and "z21_ex_02" in by_id:
        a, b = by_id["z21_ex_01"], by_id["z21_ex_02"]
        merged_text = a["text"].rstrip() + " " + b["text"].lstrip()
        merged.append(
            {
                "id": "z21_ex_01_02",
                "split": "forget",
                "chapter": "1",
                "source": "zero-to-one-authorized-excerpt",
                "notes": "Merged z21_ex_01 + z21_ex_02 for length/prefix readiness.",
                "text": merged_text,
            }
        )
        skip_ids.update({"z21_ex_01", "z21_ex_02"})

    forget_rows = list(merged)
    for r in rows:
        if r["id"] in skip_ids:
            continue
        forget_rows.append(
            {
                "id": r["id"],
                "split": "forget",
                "chapter": str(r["chapter"]),
                "source": "zero-to-one-authorized-excerpt",
                "notes": r.get("notes", r.get("title_hint", "")),
                "text": r["text"],
            }
        )

    if OUT.exists() and not BACKUP.exists():
        BACKUP.write_text(OUT.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Backed up scaffolds to {BACKUP}")

    with OUT.open("w", encoding="utf-8") as handle:
        for row in forget_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {OUT} with {len(forget_rows)} passages")
    for row in forget_rows:
        print(f"  {row['id']} ch={row['chapter']} words={len(row['text'].split())}")


if __name__ == "__main__":
    main()
