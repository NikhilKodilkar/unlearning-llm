"""Contrastive gradient-ascent unlearning with retain CE + frozen-base KL."""

from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from .config import AppConfig
from .datasets import CausalLMDataset, load_jsonl
from .lora_init import attach_lora, grouped_lora_grad_norms, layerwise_lora_grad_norms
from .metrics import compute_passage_metrics, summarize_split
from .model_utils import set_seed


def _batch_ce(model, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return outputs.loss


def _kl_to_ref(
    student,
    teacher,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """KL(base || student) on retain tokens — utility anchor to frozen base."""
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    with torch.no_grad():
        t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
    s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits
    s_log_probs = F.log_softmax(s_logits.float(), dim=-1)
    t_probs = F.softmax(t_logits.float(), dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1)
    mask = attention_mask.float()
    t_len = min(kl.shape[-1], mask.shape[-1])
    return (kl[..., :t_len] * mask[..., :t_len]).sum() / mask[..., :t_len].sum().clamp_min(
        1.0
    )


def evaluate_split_ce(
    model,
    tokenizer,
    passages,
    cfg: AppConfig,
    device: torch.device,
    max_passages: int | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    metrics = []
    subset = passages if max_passages is None else passages[:max_passages]
    with torch.no_grad():
        for p in subset:
            metrics.append(
                compute_passage_metrics(
                    model,
                    tokenizer,
                    p.text,
                    p.id,
                    p.split,
                    max_length=cfg.max_seq_length,
                    device=device,
                )
            )
    if was_training:
        model.train()
    return summarize_split(metrics)


def _mean_forget_entropy(
    model,
    tokenizer,
    forget,
    cfg: AppConfig,
    device: torch.device,
    sample_n: int = 8,
) -> float:
    entropies = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for p in forget[: min(sample_n, len(forget))]:
            m = compute_passage_metrics(
                model,
                tokenizer,
                p.text,
                p.id,
                p.split,
                max_length=cfg.max_seq_length,
                device=device,
            )
            entropies.append(m.mean_entropy)
    if was_training:
        model.train()
    return float(sum(entropies) / max(len(entropies), 1))


def run_unlearning(
    base_model,
    tokenizer,
    cfg: AppConfig,
    device: torch.device,
    teacher_model=None,
) -> dict[str, Any]:
    set_seed(cfg.unlearning.seed)
    forget = load_jsonl(cfg.forget_path)
    retain_train = load_jsonl(cfg.retain_train_path)
    retain_eval = load_jsonl(cfg.retain_eval_path)

    if cfg.unlearning.lambda_kl > 0 and teacher_model is None:
        raise ValueError(
            "lambda_kl > 0 requires a frozen teacher_model (pass via 04_unlearn.py)"
        )

    model = attach_lora(base_model, cfg)
    model.train()

    forget_ds = CausalLMDataset(forget, tokenizer, cfg.max_seq_length)
    retain_ds = CausalLMDataset(retain_train, tokenizer, cfg.max_seq_length)

    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.unlearning.learning_rate,
    )

    baseline_retain_train = evaluate_split_ce(model, tokenizer, retain_train, cfg, device, max_passages=40)
    baseline_retain_eval = evaluate_split_ce(model, tokenizer, retain_eval, cfg, device)
    history: list[dict[str, Any]] = []
    global_step = 0
    stopped_early = False
    stop_reason = None

    accum = cfg.unlearning.gradient_accumulation_steps
    n_forget = len(forget_ds)

    for epoch in range(cfg.unlearning.epochs):
        order = torch.randperm(n_forget).tolist()
        optimizer.zero_grad(set_to_none=True)
        running = {
            "forget_ce": [],
            "retain_ce": [],
            "kl": [],
            "total": [],
        }

        pbar = tqdm(order, desc=f"unlearn-epoch-{epoch+1}")
        for i, f_idx in enumerate(pbar):
            r_idx = f_idx % len(retain_ds)
            f_batch = forget_ds[f_idx]
            r_batch = retain_ds[r_idx]
            f_batch = {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in f_batch.items()}
            r_batch = {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in r_batch.items()}

            forget_ce = _batch_ce(model, f_batch, device)
            retain_ce = _batch_ce(model, r_batch, device)
            loss = (-forget_ce) + cfg.unlearning.lambda_retain * retain_ce
            kl_val = None
            if cfg.unlearning.lambda_kl > 0 and teacher_model is not None:
                kl_val = _kl_to_ref(model, teacher_model, r_batch, device)
                loss = loss + cfg.unlearning.lambda_kl * kl_val

            (loss / accum).backward()
            running["forget_ce"].append(float(forget_ce.detach().item()))
            running["retain_ce"].append(float(retain_ce.detach().item()))
            running["total"].append(float(loss.detach().item()))
            if kl_val is not None:
                running["kl"].append(float(kl_val.detach().item()))

            if (i + 1) % accum == 0 or (i + 1) == len(order):
                grad_norms = layerwise_lora_grad_norms(model)
                grad_groups = grouped_lora_grad_norms(model)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    cfg.unlearning.max_grad_norm,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.unlearning.log_every_steps == 0:
                    step_log = {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "forget_ce": float(
                            sum(running["forget_ce"][-accum:])
                            / max(len(running["forget_ce"][-accum:]), 1)
                        ),
                        "retain_ce": float(
                            sum(running["retain_ce"][-accum:])
                            / max(len(running["retain_ce"][-accum:]), 1)
                        ),
                        "kl": float(
                            sum(running["kl"][-accum:]) / max(len(running["kl"][-accum:]), 1)
                        )
                        if running["kl"]
                        else None,
                        "loss": float(
                            sum(running["total"][-accum:])
                            / max(len(running["total"][-accum:]), 1)
                        ),
                        "grad_norm_mean": float(
                            sum(grad_norms.values()) / max(len(grad_norms), 1)
                        ),
                        "grad_norms_by_group": grad_groups,
                        "grad_norms_sample": dict(list(grad_norms.items())[:8]),
                    }
                    history.append(step_log)
                    pbar.set_postfix(
                        {
                            "f_ce": f"{step_log['forget_ce']:.3f}",
                            "r_ce": f"{step_log['retain_ce']:.3f}",
                            "kl": f"{(step_log['kl'] or 0):.3f}",
                        }
                    )

        forget_eval = evaluate_split_ce(model, tokenizer, forget, cfg, device)
        retain_train_eval = evaluate_split_ce(
            model, tokenizer, retain_train, cfg, device, max_passages=40
        )
        retain_heldout = evaluate_split_ce(model, tokenizer, retain_eval, cfg, device)
        mean_forget_h = _mean_forget_entropy(model, tokenizer, forget, cfg, device)

        baseline_ppl = baseline_retain_eval["mean_perplexity"]
        heldout_ppl = retain_heldout["mean_perplexity"]
        ppl_increase_pct = (
            100.0 * (heldout_ppl - baseline_ppl) / max(baseline_ppl, 1e-8)
        )
        two_sided_ppl_shift_pct = abs(ppl_increase_pct)

        epoch_summary = {
            "epoch": epoch + 1,
            "forget_eval": forget_eval,
            "retain_train_eval_sample": retain_train_eval,
            "retain_eval_heldout": retain_heldout,
            "mean_forget_entropy_sample": mean_forget_h,
            "heldout_retain_ppl_increase_pct": float(ppl_increase_pct),
            "two_sided_ppl_shift_pct": float(two_sided_ppl_shift_pct),
        }
        history.append({"epoch_eval": epoch_summary})

        es = cfg.unlearning.early_stop
        if es.enabled:
            entropy_ok = es.forget_entropy_min <= mean_forget_h <= es.forget_entropy_max
            if getattr(es, "two_sided_retain_ppl", True):
                ppl_ok = two_sided_ppl_shift_pct <= es.max_retain_ppl_abs_shift_pct
            else:
                ppl_ok = ppl_increase_pct <= es.max_retain_ppl_increase_pct
            if (
                forget_eval["mean_ce"] >= es.forget_ce_min
                and entropy_ok
                and ppl_ok
            ):
                stopped_early = True
                stop_reason = {
                    "forget_ce": forget_eval["mean_ce"],
                    "forget_entropy": mean_forget_h,
                    "heldout_retain_ppl_increase_pct": ppl_increase_pct,
                    "two_sided_ppl_shift_pct": two_sided_ppl_shift_pct,
                    "heldout_retain_ppl": heldout_ppl,
                    "baseline_heldout_ppl": baseline_ppl,
                    "two_sided_retain_ppl": bool(
                        getattr(es, "two_sided_retain_ppl", True)
                    ),
                }
                break

    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.adapter_dir)
    tokenizer.save_pretrained(cfg.adapter_dir)

    result = {
        "adapter_dir": str(cfg.adapter_dir),
        "baseline_retain_train_sample": baseline_retain_train,
        "baseline_retain_eval": baseline_retain_eval,
        "history": history,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "final_forget": evaluate_split_ce(model, tokenizer, forget, cfg, device),
        "final_retain_train_sample": evaluate_split_ce(
            model, tokenizer, retain_train, cfg, device, max_passages=40
        ),
        "final_retain_eval": evaluate_split_ce(model, tokenizer, retain_eval, cfg, device),
        "hyperparams": {
            "lambda_retain": cfg.unlearning.lambda_retain,
            "lambda_kl": cfg.unlearning.lambda_kl,
            "learning_rate": cfg.unlearning.learning_rate,
            "max_retain_ppl_increase_pct": cfg.unlearning.early_stop.max_retain_ppl_increase_pct,
            "max_retain_ppl_abs_shift_pct": getattr(
                cfg.unlearning.early_stop, "max_retain_ppl_abs_shift_pct", 2.0
            ),
            "two_sided_retain_ppl": bool(
                getattr(cfg.unlearning.early_stop, "two_sided_retain_ppl", True)
            ),
            "epochs": cfg.unlearning.epochs,
        },
    }

    hist_path = cfg.metrics_dir / "unlearn_history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
