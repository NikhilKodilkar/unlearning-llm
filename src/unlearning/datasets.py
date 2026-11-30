"""Contrastive dataset loading for forget / retain / control splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset


REQUIRED_FIELDS = ("id", "split", "chapter", "text")


@dataclass
class Passage:
    id: str
    split: str
    chapter: str
    text: str
    source: str = ""
    notes: str = ""

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Passage":
        missing = [name for name in REQUIRED_FIELDS if name not in row]
        if missing:
            raise ValueError(f"Passage missing fields: {missing}")
        return cls(
            id=str(row["id"]),
            split=str(row["split"]),
            chapter=str(row["chapter"]),
            text=str(row["text"]).strip(),
            source=str(row.get("source", "")),
            notes=str(row.get("notes", "")),
        )


def load_jsonl(path: Path) -> list[Passage]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    passages: list[Passage] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
            passages.append(Passage.from_dict(row))
    return passages


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class CausalLMDataset(Dataset):
    """Tokenized passages for next-token prediction / unlearning."""

    def __init__(
        self,
        passages: list[Passage],
        tokenizer,
        max_length: int = 512,
    ) -> None:
        self.passages = passages
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.passages)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        passage = self.passages[index]
        encoded = self.tokenizer(
            passage.text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "passage_id": passage.id,
        }


def cycle_pairs(
    forget: list[Passage],
    retain: list[Passage],
) -> Iterator[tuple[Passage, Passage]]:
    """Yield aligned forget/retain pairs; retain cycles if shorter."""
    if not forget:
        raise ValueError("Forget set is empty")
    if not retain:
        raise ValueError("Retain set is empty")
    retain_len = len(retain)
    for idx, forget_item in enumerate(forget):
        yield forget_item, retain[idx % retain_len]
