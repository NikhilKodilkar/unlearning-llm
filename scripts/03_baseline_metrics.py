"""Step 4: Log baseline CE / entropy / MIA / semantic probes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.audit import save_json
from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer
from unlearning.verify import run_verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline distribution logging")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = load_tokenizer(cfg)
    model, device = load_base_model(cfg)
    report = run_verification(model, tokenizer, cfg, device, tag="pre")
    out = cfg.metrics_dir / "baseline_metrics.json"
    save_json(out, report)
    print(f"Wrote {out}")
    for split in ("forget", "retain", "control"):
        print(split, report[split]["summary"])
    if report.get("semantic_probes", {}).get("summary"):
        print("semantic_probes", report["semantic_probes"]["summary"])
    print("mia_verdict:", report["mia_suite"]["ingestion_verdict"]["verdict"])


if __name__ == "__main__":
    main()
