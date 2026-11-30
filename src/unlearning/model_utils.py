"""Model / tokenizer loading and device helpers."""

from __future__ import annotations

import os
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import AppConfig


def resolve_device(device_pref: str) -> torch.device:
    pref = device_pref.strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DEVICE=cuda but CUDA is not available")
        return torch.device("cuda")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokenizer(cfg: AppConfig):
    token = os.getenv("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        trust_remote_code=cfg.trust_remote_code,
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def input_device_for(model) -> torch.device:
    """Device for input tensors (first parameter), safe with device_map=auto."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def load_base_model(cfg: AppConfig, device: torch.device | None = None):
    token = os.getenv("HF_TOKEN") or None
    preferred = device or resolve_device(cfg.device)
    kwargs: dict[str, Any] = {
        "trust_remote_code": cfg.trust_remote_code,
        "torch_dtype": cfg.torch_dtype,
        "token": token,
    }
    if preferred.type == "cuda":
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kwargs)
    if preferred.type == "cpu":
        model = model.to(preferred)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    model.eval()
    return model, input_device_for(model)


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
