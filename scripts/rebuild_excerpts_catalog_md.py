"""Rebuild EXCERPTS_CATALOG.md from excerpts_catalog.jsonl."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSONL = ROOT / "data" / "excerpts_catalog.jsonl"
OUT = ROOT / "data" / "EXCERPTS_CATALOG.md"


def main() -> None:
    rows = []
    for line in JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))

    lines: list[str] = [
        "# Zero to One — forget-set excerpt catalog",
        "",
        f"Target was **8–12**; catalog now has **{len(rows)}** passages covering chapters **1–5 and 8**.",
        "Prefix probe needs ≥ ~100 tokens (~100+ words).",
        "",
        "| # | ID | Chapter | Words | Prefix-ready? | Notes |",
        "|---|----|---------|-------|---------------|-------|",
    ]
    for r in rows:
        ready = "**Yes**" if r["length_ok_for_prefix_probe"] else "No (short)"
        if r["approx_words"] < 150 and r["length_ok_for_prefix_probe"]:
            ready = "Borderline"
        note = r["title_hint"].replace("|", "/")
        lines.append(
            f"| {r['n']} | `{r['id']}` | {r['chapter']} | ~{r['approx_words']} | {ready} | {note} |"
        )

    lines.extend(
        [
            "",
            "Machine-readable source: `excerpts_catalog.jsonl`",
            "",
            "## Coverage",
            "",
        ]
    )
    counts = Counter(r["chapter"] for r in rows)
    for ch in sorted(counts, key=lambda x: (len(str(x)), str(x))):
        lines.append(f"- Chapter {ch}: {counts[ch]} excerpt(s)")

    lines.extend(
        [
            "",
            "## Flags",
            "",
            "- `z21_ex_15` (Ch.5 proprietary tech) is **truncated mid-sentence** at the Amazon bookstore example — optional to complete later.",
            "- `z21_ex_01` and `z21_ex_02` are short; can merge at compile time.",
            "- Ready to compile into `forget.jsonl` when you say go.",
            "",
            "---",
            "",
        ]
    )

    for r in rows:
        lines.append(f"## {r['n']}. `{r['id']}` — Chapter {r['chapter']}")
        lines.append("")
        lines.append(f"*{r['title_hint']}* — {r['notes']}")
        lines.append("")
        for para in r["text"].split("\n"):
            if para.strip():
                lines.append(f"> {para}")
            else:
                lines.append(">")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT} ({len(rows)} excerpts)")


if __name__ == "__main__":
    main()
