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
from unlearning.unlearn_npo import run_unlearning_npo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run targeted unlearning")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Override adapter output directory (default: config ADAPTER_DIR)",
    )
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
    if args.adapter_dir:
        cfg.adapter_dir = Path(args.adapter_dir)
    tokenizer = load_tokenizer(cfg)
    model, device = load_base_model(cfg)

    objective = getattr(cfg.unlearning, "objective", "ga")
    teacher = None
    want_teacher = (
        cfg.unlearning.lambda_kl > 0
        or objective == "npo"
        or args.with_kl_teacher
    ) and not args.no_kl_teacher
    if want_teacher:
        print(
            f"Loading frozen teacher (objective={objective}, "
            f"lambda_kl={cfg.unlearning.lambda_kl})..."
        )
        teacher, _ = load_base_model(cfg)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if objective == "npo":
        result = run_unlearning_npo(
            model, tokenizer, cfg, device, teacher_model=teacher
        )
    else:
        result = run_unlearning(model, tokenizer, cfg, device, teacher_model=teacher)
    print(f"Adapter saved to {result['adapter_dir']}")
    print("final_forget:", result["final_forget"])
    print("final_retain_eval:", result.get("final_retain_eval"))
    print("stopped_early:", result["stopped_early"], result["stop_reason"])
    if result.get("final_conceptual_keyword_leak"):
        print("keyword_leak:", result["final_conceptual_keyword_leak"]["rate"])


if __name__ == "__main__":
    main()
