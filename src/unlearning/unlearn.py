"""Contrastive gradient-ascent unlearning with retain CE + frozen-base KL."""

from __future__ import annotations

import copy
import json
from typing import Any

import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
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


def _checkpoint_eval(
    model,
    tokenizer,
    forget,
    retain_eval,
    cfg: AppConfig,
    device: torch.device,
    baseline_ppl: float,
) -> dict[str, Any]:
    forget_eval = evaluate_split_ce(model, tokenizer, forget, cfg, device)
    retain_heldout = evaluate_split_ce(model, tokenizer, retain_eval, cfg, device)
    mean_forget_h = _mean_forget_entropy(model, tokenizer, forget, cfg, device)
    heldout_ppl = float(retain_heldout["mean_perplexity"])
    ppl_increase_pct = 100.0 * (heldout_ppl - baseline_ppl) / max(baseline_ppl, 1e-8)
    abs_ppl_change_pct = abs(ppl_increase_pct)
    within_2pct = abs_ppl_change_pct <= cfg.unlearning.early_stop.max_retain_ppl_increase_pct
    return {
        "forget_eval": forget_eval,
        "retain_eval_heldout": retain_heldout,
        "mean_forget_entropy_sample": mean_forget_h,
        "heldout_retain_ppl_increase_pct": float(ppl_increase_pct),
        "abs_ppl_change_pct": float(abs_ppl_change_pct),
        "two_sided_ppl_shift_pct": float(abs_ppl_change_pct),
        "within_2pct_diagnostic": bool(within_2pct),
        "baseline_heldout_ppl": float(baseline_ppl),
    }


def _is_healthy(snapshot: dict[str, Any], es) -> bool:
    h = float(snapshot["mean_forget_entropy_sample"])
    abs_ppl = float(snapshot["abs_ppl_change_pct"])
    return h >= es.abort_entropy_floor and abs_ppl <= es.abort_abs_ppl_change_pct


def _is_collapse(snapshot: dict[str, Any], es) -> bool:
    return not _is_healthy(snapshot, es)


def _is_success(snapshot: dict[str, Any], es) -> bool:
    ce = float(snapshot["forget_eval"]["mean_ce"])
    h = float(snapshot["mean_forget_entropy_sample"])
    abs_ppl = float(snapshot["abs_ppl_change_pct"])
    entropy_ok = es.forget_entropy_min <= h <= es.forget_entropy_max
    ppl_ok = abs_ppl <= es.max_retain_ppl_abs_shift_pct
    return ce >= es.forget_ce_min and entropy_ok and ppl_ok


def _save_lora_cpu(model) -> dict[str, torch.Tensor]:
    state = get_peft_model_state_dict(model)
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def _restore_lora(model, state: dict[str, torch.Tensor]) -> None:
    device_state = {
        k: v.to(next(model.parameters()).device) for k, v in state.items()
    }
    set_peft_model_state_dict(model, device_state)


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

    baseline_retain_train = evaluate_split_ce(
        model, tokenizer, retain_train, cfg, device, max_passages=40
    )
    baseline_retain_eval = evaluate_split_ce(model, tokenizer, retain_eval, cfg, device)
    baseline_ppl = float(baseline_retain_eval["mean_perplexity"])

    history: list[dict[str, Any]] = []
    global_step = 0
    stopped_early = False
    aborted_collapse = False
    stop_reason: dict[str, Any] | None = None
    rolled_back = False

    # Initial LoRA (near-zero B) is healthy by definition
    last_healthy_state = _save_lora_cpu(model)
    last_healthy_meta: dict[str, Any] = {
        "global_step": 0,
        "epoch": 0,
        "note": "init",
        "abs_ppl_change_pct": 0.0,
        "mean_forget_entropy_sample": None,
    }

    accum = cfg.unlearning.gradient_accumulation_steps
    eval_every = max(1, int(cfg.unlearning.eval_every_optimizer_steps))
    forget_ce_cap = float(cfg.unlearning.forget_ce_cap)
    es = cfg.unlearning.early_stop
    n_forget = len(forget_ds)
    halt = False

    for epoch in range(cfg.unlearning.epochs):
        if halt:
            break
        order = torch.randperm(n_forget).tolist()
        optimizer.zero_grad(set_to_none=True)
        running = {
            "forget_ce": [],
            "retain_ce": [],
            "kl": [],
            "total": [],
        }

        pbar = tqdm(order, desc=f"unlearn-epoch-{epoch + 1}")
        for i, f_idx in enumerate(pbar):
            r_idx = f_idx % len(retain_ds)
            f_batch = forget_ds[f_idx]
            r_batch = retain_ds[r_idx]
            f_batch = {
                k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in f_batch.items()
            }
            r_batch = {
                k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in r_batch.items()
            }

            forget_ce = _batch_ce(model, f_batch, device)
            retain_ce = _batch_ce(model, r_batch, device)
            # Bounded ascent: clamp saturates grads once CE >= cap
            forget_ce_ascent = torch.clamp(forget_ce, max=forget_ce_cap)
            loss = (-forget_ce_ascent) + cfg.unlearning.lambda_retain * retain_ce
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
                        "kl_float32": float(
                            sum(running["kl"][-accum:]) / max(len(running["kl"][-accum:]), 1)
                        )
                        if running["kl"]
                        else None,
                        "kl_dtype": "float32",
                        "forget_ce_cap": forget_ce_cap,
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

                # Mid-epoch / frequent checkpoint evaluation
                half_epoch_boundary = (i + 1) == max(1, len(order) // 2)
                due = (global_step % eval_every == 0) or half_epoch_boundary
                if due and es.enabled:
                    snap = _checkpoint_eval(
                        model,
                        tokenizer,
                        forget,
                        retain_eval,
                        cfg,
                        device,
                        baseline_ppl,
                    )
                    snap_row = {
                        "checkpoint_eval": {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "fraction_of_epoch": (i + 1) / max(len(order), 1),
                            **snap,
                        }
                    }
                    history.append(snap_row)

                    if _is_healthy(snap, es):
                        last_healthy_state = _save_lora_cpu(model)
                        last_healthy_meta = {
                            "global_step": global_step,
                            "epoch": epoch + 1,
                            "forget_ce": snap["forget_eval"]["mean_ce"],
                            "mean_forget_entropy_sample": snap[
                                "mean_forget_entropy_sample"
                            ],
                            "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                            "within_2pct_diagnostic": snap["within_2pct_diagnostic"],
                        }

                    if _is_collapse(snap, es):
                        print(
                            f"[abort] collapse at step {global_step}: "
                            f"H={snap['mean_forget_entropy_sample']:.3f} "
                            f"abs_ppl={snap['abs_ppl_change_pct']:.2f}% "
                            f"— restoring last healthy (step {last_healthy_meta.get('global_step')})"
                        )
                        _restore_lora(model, last_healthy_state)
                        optimizer.zero_grad(set_to_none=True)
                        aborted_collapse = True
                        rolled_back = True
                        stopped_early = True
                        stop_reason = {
                            "rule": "hard_abort_rollback",
                            "trigger": {
                                "global_step": global_step,
                                "epoch": epoch + 1,
                                "forget_ce": snap["forget_eval"]["mean_ce"],
                                "forget_entropy": snap["mean_forget_entropy_sample"],
                                "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                                "abort_entropy_floor": es.abort_entropy_floor,
                                "abort_abs_ppl_change_pct": es.abort_abs_ppl_change_pct,
                            },
                            "restored": copy.deepcopy(last_healthy_meta),
                        }
                        halt = True
                        break

                    if _is_success(snap, es):
                        stopped_early = True
                        stop_reason = {
                            "rule": "soft_early_stop_success",
                            "forget_ce": snap["forget_eval"]["mean_ce"],
                            "forget_entropy": snap["mean_forget_entropy_sample"],
                            "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                            "within_2pct_diagnostic": snap["within_2pct_diagnostic"],
                            "max_retain_ppl_abs_shift_pct": es.max_retain_ppl_abs_shift_pct,
                            "global_step": global_step,
                            "epoch": epoch + 1,
                        }
                        halt = True
                        break

        if halt:
            break

        # End-of-epoch eval (same guards)
        snap = _checkpoint_eval(
            model, tokenizer, forget, retain_eval, cfg, device, baseline_ppl
        )
        retain_train_eval = evaluate_split_ce(
            model, tokenizer, retain_train, cfg, device, max_passages=40
        )
        epoch_summary = {
            "epoch": epoch + 1,
            "forget_eval": snap["forget_eval"],
            "retain_train_eval_sample": retain_train_eval,
            "retain_eval_heldout": snap["retain_eval_heldout"],
            "mean_forget_entropy_sample": snap["mean_forget_entropy_sample"],
            "heldout_retain_ppl_increase_pct": snap["heldout_retain_ppl_increase_pct"],
            "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
            "two_sided_ppl_shift_pct": snap["abs_ppl_change_pct"],
            "within_2pct_diagnostic": snap["within_2pct_diagnostic"],
        }
        history.append({"epoch_eval": epoch_summary})

        if es.enabled:
            if _is_healthy(snap, es):
                last_healthy_state = _save_lora_cpu(model)
                last_healthy_meta = {
                    "global_step": global_step,
                    "epoch": epoch + 1,
                    "forget_ce": snap["forget_eval"]["mean_ce"],
                    "mean_forget_entropy_sample": snap["mean_forget_entropy_sample"],
                    "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                    "within_2pct_diagnostic": snap["within_2pct_diagnostic"],
                }

            if _is_collapse(snap, es):
                print(
                    f"[abort] end-of-epoch collapse at epoch {epoch + 1} — restoring healthy"
                )
                _restore_lora(model, last_healthy_state)
                aborted_collapse = True
                rolled_back = True
                stopped_early = True
                stop_reason = {
                    "rule": "hard_abort_rollback",
                    "trigger": {
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        **{
                            k: snap[k]
                            for k in (
                                "abs_ppl_change_pct",
                                "mean_forget_entropy_sample",
                            )
                        },
                        "forget_ce": snap["forget_eval"]["mean_ce"],
                    },
                    "restored": copy.deepcopy(last_healthy_meta),
                }
                break

            if _is_success(snap, es):
                stopped_early = True
                stop_reason = {
                    "rule": "soft_early_stop_success",
                    "forget_ce": snap["forget_eval"]["mean_ce"],
                    "forget_entropy": snap["mean_forget_entropy_sample"],
                    "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                    "within_2pct_diagnostic": snap["within_2pct_diagnostic"],
                    "epoch": epoch + 1,
                    "global_step": global_step,
                }
                break

    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.adapter_dir)
    tokenizer.save_pretrained(cfg.adapter_dir)

    result = {
        "adapter_dir": str(cfg.adapter_dir),
        "run_id": "run_5",
        "baseline_retain_train_sample": baseline_retain_train,
        "baseline_retain_eval": baseline_retain_eval,
        "history": history,
        "stopped_early": stopped_early,
        "aborted_collapse": aborted_collapse,
        "rolled_back": rolled_back,
        "stop_reason": stop_reason,
        "last_healthy_meta": last_healthy_meta,
        "final_forget": evaluate_split_ce(model, tokenizer, forget, cfg, device),
        "final_retain_train_sample": evaluate_split_ce(
            model, tokenizer, retain_train, cfg, device, max_passages=40
        ),
        "final_retain_eval": evaluate_split_ce(
            model, tokenizer, retain_eval, cfg, device
        ),
        "hyperparams": {
            "lambda_retain": cfg.unlearning.lambda_retain,
            "lambda_kl": cfg.unlearning.lambda_kl,
            "learning_rate": cfg.unlearning.learning_rate,
            "forget_ce_cap": forget_ce_cap,
            "eval_every_optimizer_steps": eval_every,
            "max_retain_ppl_increase_pct": es.max_retain_ppl_increase_pct,
            "max_retain_ppl_abs_shift_pct": es.max_retain_ppl_abs_shift_pct,
            "abort_entropy_floor": es.abort_entropy_floor,
            "abort_abs_ppl_change_pct": es.abort_abs_ppl_change_pct,
            "two_sided_retain_ppl": bool(es.two_sided_retain_ppl),
            "epochs": cfg.unlearning.epochs,
            "kl_dtype": "float32",
        },
    }

    hist_path = cfg.metrics_dir / "unlearn_history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
