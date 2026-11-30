"""LoRA attachment with Kaiming-Normal A / Zero B initialization."""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

from .config import AppConfig, LoRAConfig


def build_peft_config(lora: LoRAConfig) -> LoraConfig:
    return LoraConfig(
        r=lora.r,
        lora_alpha=lora.lora_alpha,
        lora_dropout=lora.lora_dropout,
        bias=lora.bias,
        task_type=lora.task_type,
        target_modules=list(lora.target_modules),
    )


def kaiming_zero_init_lora(model: PeftModel) -> int:
    """
    Re-init LoRA adapters: A ~ Kaiming Normal, B = 0.
    Preserves activation variance at step 0 (ΔW = BA ≈ 0) while giving
    A a healthy fan-in scale for subsequent gradient ascent.
    """
    n_a = 0
    n_b = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        # PEFT names typically contain lora_A / lora_B
        is_a = "lora_a" in lname
        is_b = "lora_b" in lname
        if not (is_a or is_b):
            continue
        with torch.no_grad():
            if is_a:
                nn.init.kaiming_normal_(param, a=0.0, mode="fan_in", nonlinearity="linear")
                n_a += 1
            elif is_b:
                nn.init.zeros_(param)
                n_b += 1
    if n_a == 0 and n_b == 0:
        raise RuntimeError("No LoRA A/B parameters found to initialize")
    return n_a + n_b


def _present_module_leaf_names(model) -> set[str]:
    names: set[str] = set()
    for name, _module in model.named_modules():
        leaf = name.split(".")[-1] if name else name
        if leaf:
            names.add(leaf)
    return names


def attach_lora(model, cfg: AppConfig) -> PeftModel:
    present = _present_module_leaf_names(model)
    targets = [t for t in cfg.lora.target_modules if t in present]
    missing = [t for t in cfg.lora.target_modules if t not in present]
    if missing:
        print(f"LoRA targets not found in model (skipped): {missing}")
    if not targets:
        raise RuntimeError(
            f"None of configured LoRA targets found. Present sample: {sorted(present)[:40]}"
        )
    # Use filtered targets without mutating config permanently
    from dataclasses import replace

    lora_cfg = replace(cfg.lora, target_modules=targets)
    peft_cfg = build_peft_config(lora_cfg)
    peft_model = get_peft_model(model, peft_cfg)
    if cfg.lora.init_method == "kaiming_zero":
        kaiming_zero_init_lora(peft_model)
    peft_model.print_trainable_parameters()
    peft_model.train()
    return peft_model


def layerwise_lora_grad_norms(model: PeftModel) -> dict[str, float]:
    norms: dict[str, float] = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        lname = name.lower()
        if "lora_a" not in lname and "lora_b" not in lname:
            continue
        norms[name] = float(param.grad.detach().norm().item())
    return norms


def _module_group(param_name: str) -> str:
    """Bucket LoRA params into architecture groups for Qwen3.5-style stacks."""
    lname = param_name.lower()
    linear_attn_markers = (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
        "gated",
        "delta",
        "linear_attn",
        "conv1d",
    )
    full_attn_markers = ("q_proj", "k_proj", "v_proj", "o_proj", "self_attn", "attention")
    mlp_markers = ("gate_proj", "up_proj", "down_proj", "mlp")
    for marker in linear_attn_markers:
        if marker in lname:
            return "gated_deltanet_linear_attn"
    for marker in full_attn_markers:
        if marker in lname:
            return "full_attention"
    for marker in mlp_markers:
        if marker in lname:
            return "mlp"
    return "other"


def grouped_lora_grad_norms(model: PeftModel) -> dict[str, float]:
    """Mean LoRA grad L2 norm by module group."""
    buckets: dict[str, list[float]] = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        lname = name.lower()
        if "lora_a" not in lname and "lora_b" not in lname:
            continue
        group = _module_group(name)
        buckets.setdefault(group, []).append(float(param.grad.detach().norm().item()))
    return {
        group: float(sum(vals) / max(len(vals), 1))
        for group, vals in sorted(buckets.items())
    }
