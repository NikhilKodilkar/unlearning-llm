"""Step 5: Contrastive LoRA gradient-ascent unlearning loop."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unlearning.config import load_config
from unlearning.model_utils import load_base_model, load_tokenizer
from unlearning.unlearn import run_unlearning


def main() -> None:
    parser = argparse.ArgumentParser(description="Run targeted unlearning")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--with-kl-teacher",
        action="store_true",
        help="Force loading a frozen base teacher even if lambda_kl is 0",
    )
    parser.add_argument(
        "--no-kl-teacher",
        action="store_true",
        help="Disable KL teacher even if lambda_kl > 0 (not recommended)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = load_tokenizer(cfg)
    model, device = load_base_model(cfg)

    teacher = None
    want_kl = (cfg.unlearning.lambda_kl > 0 or args.with_kl_teacher) and not args.no_kl_teacher
    if want_kl:
        print(f"Loading frozen KL teacher (lambda_kl={cfg.unlearning.lambda_kl})...")
        teacher, _ = load_base_model(cfg)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    result = run_unlearning(model, tokenizer, cfg, device, teacher_model=teacher)
    print(f"Adapter saved to {result['adapter_dir']}")
    print("final_forget:", result["final_forget"])
    print("final_retain_eval:", result["final_retain_eval"])
    print("stopped_early:", result["stopped_early"], result["stop_reason"])


if __name__ == "__main__":
    main()
