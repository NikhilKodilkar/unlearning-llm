"""Token-level CE loss, Shannon entropy, and entropy variance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PassageMetrics:
    passage_id: str
    split: str
    mean_ce: float
    perplexity: float
    mean_entropy: float
    entropy_variance: float
    n_tokens: int
    token_ce: list[float]
    token_entropy: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    """Normalize logits over vocabulary: p = softmax(z)."""
    return F.softmax(logits, dim=-1)


def token_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Per-position CE for labels in [0, V). Positions with label < 0 are ignored
    by returning NaN so callers can mask them.
    """
    # logits: [T, V], labels: [T]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    valid = labels >= 0
    safe_labels = labels.clone()
    safe_labels[~valid] = 0
    gathered = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    ce = -gathered
    ce = ce.masked_fill(~valid, float("nan"))
    return ce


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Shannon entropy H_t = -sum_v p_t(v) log p_t(v) in nats."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


def nanmean(values: torch.Tensor) -> float:
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return float("nan")
    return float(finite.mean().item())


def nanvar(values: torch.Tensor) -> float:
    finite = values[torch.isfinite(values)]
    if finite.numel() <= 1:
        return float("nan")
    return float(finite.var(unbiased=True).item())


@torch.no_grad()
def compute_passage_metrics(
    model,
    tokenizer,
    text: str,
    passage_id: str,
    split: str,
    max_length: int = 512,
    device: torch.device | None = None,
) -> PassageMetrics:
    """Teacher-force a passage and return CE / entropy trajectories."""
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    if device is not None:
        encoded = {k: v.to(device) for k, v in encoded.items()}

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[0, :-1, :]
    labels = input_ids[0, 1:]
    # Mask padding if present
    valid_mask = attention_mask[0, 1:].bool()
    labels = labels.masked_fill(~valid_mask, -100)

    ce = token_cross_entropy(logits, labels)
    ent = token_entropy(logits)
    ent = ent.masked_fill(~valid_mask, float("nan"))

    mean_ce = nanmean(ce)
    mean_h = nanmean(ent)
    var_h = nanvar(ent)
    ppl = float(np.exp(mean_ce)) if np.isfinite(mean_ce) else float("nan")

    ce_list = [float(x) for x in ce.detach().cpu().tolist() if np.isfinite(x)]
    h_list = [float(x) for x in ent.detach().cpu().tolist() if np.isfinite(x)]

    return PassageMetrics(
        passage_id=passage_id,
        split=split,
        mean_ce=mean_ce,
        perplexity=ppl,
        mean_entropy=mean_h,
        entropy_variance=var_h,
        n_tokens=len(ce_list),
        token_ce=ce_list,
        token_entropy=h_list,
    )


def summarize_split(metrics: list[PassageMetrics]) -> dict[str, float]:
    if not metrics:
        return {
            "n_passages": 0,
            "mean_ce": float("nan"),
            "mean_perplexity": float("nan"),
            "mean_entropy": float("nan"),
            "mean_entropy_variance": float("nan"),
        }
    return {
        "n_passages": float(len(metrics)),
        "mean_ce": float(np.nanmean([m.mean_ce for m in metrics])),
        "mean_perplexity": float(np.nanmean([m.perplexity for m in metrics])),
        "mean_entropy": float(np.nanmean([m.mean_entropy for m in metrics])),
        "mean_entropy_variance": float(
            np.nanmean([m.entropy_variance for m in metrics])
        ),
    }


def collapse_guardrail(
    forget_mean_entropy: float,
    control_mean_entropy: float,
    forget_entropy_var: float,
    control_entropy_var: float,
    vocab_size: int,
    entropy_tol: float = 0.5,
    var_tol_ratio: float = 0.15,
) -> dict[str, Any]:
    """
    Detect uniform collapse vs surgical unlearning.
    Uniform max entropy ~ log(V). Collapse if H_f approaches log(V)
    while sigma^2_H also explodes away from control.
    """
    max_entropy = float(np.log(vocab_size))
    near_uniform = forget_mean_entropy > (max_entropy - entropy_tol)
    var_delta = abs(forget_entropy_var - control_entropy_var) / max(
        control_entropy_var, 1e-8
    )
    surgical = (
        (2.0 <= forget_mean_entropy <= 3.5)
        and (var_delta <= var_tol_ratio or abs(forget_mean_entropy - control_mean_entropy) <= entropy_tol)
    )
    return {
        "max_entropy_nats": max_entropy,
        "near_uniform_collapse": bool(near_uniform),
        "entropy_var_relative_delta": float(var_delta),
        "surgical_unlearning_likely": bool(surgical and not near_uniform),
    }
