"""Step 2–3: Data existence verification (pre-unlearning audit)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.audit import run_existence_audit, save_json
from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-unlearning existence audit")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = load_tokenizer(cfg)
    model, device = load_base_model(cfg)
    report = run_existence_audit(model, tokenizer, cfg, device)
    out = cfg.metrics_dir / "existence_audit.json"
    save_json(out, report)
    verdict = report["ingestion_verdict"]
    print(f"Wrote {out}")
    print("=== Mathematical ingestion gate ===")
    print("verdict:", verdict["verdict"])
    print("tests_passing:", verdict["n_tests_passing"], "/", verdict["n_tests_total"])
    print("tests:", verdict["tests"])
    print("statistics:", verdict["statistics"])
    print("applies_to_book_verbatim:", verdict["applies_to_book_verbatim"])
    print("caveat:", verdict["caveat"])
    print("loss_gap:", report["loss_gap"])
    print("mean_rouge_l:", report["prefix_completion"]["mean_rouge_l"])
    print("mink forget/control:", report["mink"]["mean_forget"], report["mink"]["mean_control"])


if __name__ == "__main__":
    main()
