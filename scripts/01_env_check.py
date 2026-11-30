"""Validate CUDA / package / config readiness before unlearning runs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from unlearning.config import load_config
from unlearning.datasets import load_jsonl


def main() -> None:
    cfg = load_config()
    print("=== Environment check ===")
    print(f"project_root: {ROOT}")
    print(f"model_id: {cfg.model_id}")
    print(f"torch: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"vram_gb: {props.total_memory / (1024**3):.2f}")
    print(f"dtype: {cfg.torch_dtype_name}")
    print(f"device_pref: {cfg.device}")
    print(f"lambda_retain={cfg.unlearning.lambda_retain} lambda_kl={cfg.unlearning.lambda_kl}")
    print(
        "early_stop max_retain_ppl_increase_pct=",
        cfg.unlearning.early_stop.max_retain_ppl_increase_pct,
    )
    for label, path in [
        ("forget", cfg.forget_path),
        ("retain_train", cfg.retain_train_path),
        ("retain_eval", cfg.retain_eval_path),
        ("control", cfg.control_path),
        ("semantic_probes", cfg.semantic_probes_path),
    ]:
        exists = path.exists()
        n = len(load_jsonl(path)) if exists else 0
        print(f"data.{label}: {path} exists={exists} n={n}")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg.metrics_dir.mkdir(parents=True, exist_ok=True)
    print("output dirs ready.")
    print("OK")


if __name__ == "__main__":
    main()
