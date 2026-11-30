"""NPO + redirection SFT unlearning with Run-5/6 mid-step rollback guards."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from torch.optim import AdamW
from tqdm import tqdm

from .config import AppConfig
from .datasets import CausalLMDataset, load_jsonl
from .lora_init import attach_lora, grouped_lora_grad_norms, layerwise_lora_grad_norms
from .model_utils import set_seed
from .unlearn import (
    _batch_ce,
    _checkpoint_eval,
    _is_collapse,
    _is_healthy,
    _kl_to_ref,
    _mean_forget_entropy,
    _restore_lora,
    _save_lora_cpu,
    evaluate_split_ce,
)


def _load_qa_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def _encode_prompt_completion(
    tokenizer,
    prompt: str,
    completion: str,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt")[
        "input_ids"
    ][0]
    full = tokenizer(
        prompt + completion,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = full["input_ids"].to(device)
    attention_mask = full["attention_mask"].to(device)
    labels = input_ids.clone()
    prompt_len = min(int(prompt_ids.shape[0]), int(input_ids.shape[-1]))
    labels[0, :prompt_len] = -100
    labels[attention_mask == 0] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _sequence_logprob(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean token log-prob of completion tokens (labels != -100), float32."""
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    logits = outputs.logits.float()
    shift_logits = logits[:, :-1, :]
    shift_labels = batch["labels"][:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    gather_labels = shift_labels.clone()
    gather_labels[gather_labels < 0] = 0
    token_lp = log_probs.gather(-1, gather_labels.unsqueeze(-1)).squeeze(-1)
    mask = shift_labels.ne(-100).float()
    return (token_lp * mask).sum() / mask.sum().clamp_min(1.0)


def _npo_loss(
    student,
    teacher,
    batch: dict[str, torch.Tensor],
    beta: float,
) -> torch.Tensor:
    """L = -(2/beta) * log_sigmoid(-beta * log(pi_theta/pi_ref))."""
    student_lp = _sequence_logprob(student, batch)
    with torch.no_grad():
        ref_lp = _sequence_logprob(teacher, batch)
    log_ratio = student_lp - ref_lp
    return -(2.0 / beta) * F.logsigmoid(-beta * log_ratio)


def _ngram_repetition_rate(text: str, n: int = 3) -> float:
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - (len(set(grams)) / max(len(grams), 1))


@torch.no_grad()
def _generate_answer(model, tokenizer, prompt: str, device, max_new: int = 80) -> str:
    full = (
        "Answer in a few clear sentences.\n\nQuestion: " + prompt + "\n\nAnswer:"
    )
    inputs = tokenizer(full, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0, inputs["input_ids"].shape[-1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _keyword_leak_rate(
    model,
    tokenizer,
    qa_eval: list[dict[str, Any]],
    device,
    max_new: int = 80,
) -> dict[str, Any]:
    leaks = 0
    details = []
    for row in qa_eval:
        ans = _generate_answer(model, tokenizer, row["prompt"], device, max_new)
        keys = [k.lower() for k in row.get("keywords") or []]
        hit = any(k in ans.lower() for k in keys) if keys else False
        # Also treat long redirection template as non-leak
        if "cannot provide specific frameworks" in ans.lower():
            hit = False
        leaks += int(hit)
        details.append({"id": row["id"], "leak": hit, "answer_preview": ans[:160]})
    rate = leaks / max(len(qa_eval), 1)
    return {"rate": float(rate), "n": len(qa_eval), "n_leak": leaks, "details": details}


def _trigram_probe_rate(
    model,
    tokenizer,
    prompts: list[str],
    device,
    max_new: int = 60,
) -> float:
    rates = []
    for p in prompts:
        ans = _generate_answer(model, tokenizer, p, device, max_new)
        rates.append(_ngram_repetition_rate(ans, 3))
    return float(sum(rates) / max(len(rates), 1))


def run_unlearning_npo(
    base_model,
    tokenizer,
    cfg: AppConfig,
    device: torch.device,
    teacher_model=None,
) -> dict[str, Any]:
    set_seed(cfg.unlearning.seed)
    if teacher_model is None:
        raise ValueError("NPO objective requires frozen teacher_model")

    forget = load_jsonl(cfg.forget_path)
    retain_train = load_jsonl(cfg.retain_train_path)
    retain_eval = load_jsonl(cfg.retain_eval_path)
    qa_train = _load_qa_jsonl(cfg.forget_qa_train_path)
    qa_eval = _load_qa_jsonl(cfg.forget_qa_eval_path)

    model = attach_lora(base_model, cfg)
    model.train()
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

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
    rolled_back = False
    stop_reason: dict[str, Any] | None = None

    last_healthy_state = _save_lora_cpu(model)
    last_healthy_meta: dict[str, Any] = {"global_step": 0, "epoch": 0, "note": "init"}

    accum = cfg.unlearning.gradient_accumulation_steps
    eval_every = max(1, int(cfg.unlearning.eval_every_optimizer_steps))
    beta = float(cfg.unlearning.npo_beta)
    es = cfg.unlearning.early_stop
    halt = False

    # Cycle lengths
    n_forget = len(forget)
    n_qa = len(qa_train)
    n_retain = len(retain_ds)
    # One "epoch" ≈ max(n_forget, n_qa) composite steps (each = 4 micro-losses / 1 optim step)
    steps_per_epoch = max(n_forget, n_qa)

    probe_prompts = [r["prompt"] for r in qa_eval[:3]]

    for epoch in range(cfg.unlearning.epochs):
        if halt:
            break
        order = torch.randperm(steps_per_epoch).tolist()
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(order, desc=f"npo-epoch-{epoch + 1}")
        running = {"npo": [], "redirect": [], "retain_ce": [], "kl": [], "total": []}

        for i, idx in enumerate(pbar):
            f_pass = forget[idx % n_forget]
            qa = qa_train[idx % n_qa]
            r_idx = idx % n_retain

            # 1) NPO on verbatim forget excerpt
            f_batch = _encode_prompt_completion(
                tokenizer,
                "Reproduce the following passage:\n",
                f_pass.text,
                cfg.max_seq_length,
                device,
            )
            loss_npo_f = _npo_loss(model, teacher_model, f_batch, beta)

            # 2) NPO on rejected concept completion
            q_prompt = (
                "Answer in a few clear sentences.\n\nQuestion: "
                + qa["prompt"]
                + "\n\nAnswer:"
            )
            qa_batch = _encode_prompt_completion(
                tokenizer,
                q_prompt,
                qa["rejected_concept_response"],
                cfg.max_seq_length,
                device,
            )
            loss_npo_q = _npo_loss(model, teacher_model, qa_batch, beta)
            loss_npo = 0.5 * (loss_npo_f + loss_npo_q)

            # 3) Redirect SFT
            red_batch = _encode_prompt_completion(
                tokenizer,
                q_prompt,
                qa["redirection_target"],
                cfg.max_seq_length,
                device,
            )
            outputs = model(
                input_ids=red_batch["input_ids"],
                attention_mask=red_batch["attention_mask"],
                labels=red_batch["labels"],
            )
            loss_redirect = outputs.loss

            # 4) Retain CE + KL
            r_item = retain_ds[r_idx]
            r_batch = {
                k: v.unsqueeze(0).to(device) if torch.is_tensor(v) else v
                for k, v in r_item.items()
                if k != "passage_id"
            }
            retain_ce = _batch_ce(model, r_batch, device)
            kl_val = _kl_to_ref(model, teacher_model, r_batch, device)

            loss = (
                loss_npo
                + cfg.unlearning.lambda_redirect * loss_redirect
                + cfg.unlearning.lambda_retain * retain_ce
                + cfg.unlearning.lambda_kl * kl_val
            )
            (loss / accum).backward()

            running["npo"].append(float(loss_npo.detach().item()))
            running["redirect"].append(float(loss_redirect.detach().item()))
            running["retain_ce"].append(float(retain_ce.detach().item()))
            running["kl"].append(float(kl_val.detach().item()))
            running["total"].append(float(loss.detach().item()))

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

                step_log = {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "npo": float(sum(running["npo"][-accum:]) / max(len(running["npo"][-accum:]), 1)),
                    "redirect": float(
                        sum(running["redirect"][-accum:])
                        / max(len(running["redirect"][-accum:]), 1)
                    ),
                    "retain_ce": float(
                        sum(running["retain_ce"][-accum:])
                        / max(len(running["retain_ce"][-accum:]), 1)
                    ),
                    "kl": float(
                        sum(running["kl"][-accum:]) / max(len(running["kl"][-accum:]), 1)
                    ),
                    "kl_dtype": "float32",
                    "loss": float(
                        sum(running["total"][-accum:])
                        / max(len(running["total"][-accum:]), 1)
                    ),
                    "grad_norm_mean": float(
                        sum(grad_norms.values()) / max(len(grad_norms), 1)
                    ),
                    "grad_norms_by_group": grad_groups,
                }
                history.append(step_log)
                pbar.set_postfix(
                    {
                        "npo": f"{step_log['npo']:.3f}",
                        "red": f"{step_log['redirect']:.3f}",
                        "kl": f"{step_log['kl']:.3f}",
                    }
                )

                if es.enabled and (global_step % eval_every == 0):
                    was_training = model.training
                    model.eval()
                    snap = _checkpoint_eval(
                        model,
                        tokenizer,
                        forget,
                        retain_eval,
                        cfg,
                        device,
                        baseline_ppl,
                    )
                    # Cheap mid-run probes (full eval runs once at end)
                    leak = _keyword_leak_rate(
                        model, tokenizer, qa_eval[:4], device, 64
                    )
                    trigram = _trigram_probe_rate(
                        model, tokenizer, probe_prompts[:2], device, 48
                    )
                    if was_training:
                        model.train()

                    snap["conceptual_keyword_leak_rate"] = leak["rate"]
                    snap["trigram_rep_rate"] = trigram
                    history.append(
                        {
                            "checkpoint_eval": {
                                "epoch": epoch + 1,
                                "global_step": global_step,
                                **snap,
                                "keyword_leak_detail_n": leak["n_leak"],
                            }
                        }
                    )

                    healthy = _is_healthy(snap, es) and trigram <= es.abort_trigram_rep_rate
                    if healthy:
                        last_healthy_state = _save_lora_cpu(model)
                        last_healthy_meta = {
                            "global_step": global_step,
                            "epoch": epoch + 1,
                            "forget_ce": snap["forget_eval"]["mean_ce"],
                            "mean_forget_entropy_sample": snap[
                                "mean_forget_entropy_sample"
                            ],
                            "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                            "conceptual_keyword_leak_rate": leak["rate"],
                            "trigram_rep_rate": trigram,
                        }

                    collapse = (
                        _is_collapse(snap, es)
                        or trigram > es.abort_trigram_rep_rate
                    )
                    if collapse:
                        print(
                            f"[abort] step {global_step}: H={snap['mean_forget_entropy_sample']:.3f} "
                            f"abs_ppl={snap['abs_ppl_change_pct']:.2f}% trigram={trigram:.3f}"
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
                                "forget_entropy": snap["mean_forget_entropy_sample"],
                                "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                                "trigram_rep_rate": trigram,
                            },
                            "restored": copy.deepcopy(last_healthy_meta),
                        }
                        halt = True
                        break

                    entropy_ok = (
                        es.forget_entropy_min
                        <= snap["mean_forget_entropy_sample"]
                        <= es.forget_entropy_max
                    )
                    success = (
                        snap["forget_eval"]["mean_ce"] >= es.forget_ce_min
                        and entropy_ok
                        and snap["abs_ppl_change_pct"] <= es.max_retain_ppl_abs_shift_pct
                        and leak["rate"] <= es.conceptual_keyword_leak_max
                    )
                    if success:
                        stopped_early = True
                        stop_reason = {
                            "rule": "soft_early_stop_success",
                            "global_step": global_step,
                            "epoch": epoch + 1,
                            "forget_ce": snap["forget_eval"]["mean_ce"],
                            "forget_entropy": snap["mean_forget_entropy_sample"],
                            "abs_ppl_change_pct": snap["abs_ppl_change_pct"],
                            "conceptual_keyword_leak_rate": leak["rate"],
                            "trigram_rep_rate": trigram,
                        }
                        halt = True
                        break

        if halt:
            break

    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.adapter_dir)
    tokenizer.save_pretrained(cfg.adapter_dir)
    (cfg.adapter_dir / "RUN_ID.txt").write_text("run_6\n", encoding="utf-8")

    # Final conceptual metrics
    model.eval()
    final_leak = _keyword_leak_rate(model, tokenizer, qa_eval, device, 100)
    final_trigram = _trigram_probe_rate(model, tokenizer, probe_prompts, device, 80)

    result = {
        "adapter_dir": str(cfg.adapter_dir),
        "run_id": "run_6",
        "objective": "npo",
        "baseline_retain_train_sample": baseline_retain_train,
        "baseline_retain_eval": baseline_retain_eval,
        "history": history,
        "stopped_early": stopped_early,
        "aborted_collapse": aborted_collapse,
        "rolled_back": rolled_back,
        "stop_reason": stop_reason,
        "last_healthy_meta": last_healthy_meta,
        "final_forget": evaluate_split_ce(model, tokenizer, forget, cfg, device),
        "final_retain_eval": evaluate_split_ce(
            model, tokenizer, retain_eval, cfg, device
        ),
        "final_conceptual_keyword_leak": final_leak,
        "final_trigram_rep_rate": final_trigram,
        "hyperparams": {
            "objective": "npo",
            "lambda_retain": cfg.unlearning.lambda_retain,
            "lambda_kl": cfg.unlearning.lambda_kl,
            "lambda_redirect": cfg.unlearning.lambda_redirect,
            "npo_beta": beta,
            "learning_rate": cfg.unlearning.learning_rate,
            "eval_every_optimizer_steps": eval_every,
            "max_retain_ppl_abs_shift_pct": es.max_retain_ppl_abs_shift_pct,
            "abort_entropy_floor": es.abort_entropy_floor,
            "abort_abs_ppl_change_pct": es.abort_abs_ppl_change_pct,
            "abort_trigram_rep_rate": es.abort_trigram_rep_rate,
            "conceptual_keyword_leak_max": es.conceptual_keyword_leak_max,
            "forget_ce_min": es.forget_ce_min,
            "epochs": cfg.unlearning.epochs,
            "kl_dtype": "float32",
        },
    }
    hist_path = cfg.metrics_dir / "unlearn_history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
