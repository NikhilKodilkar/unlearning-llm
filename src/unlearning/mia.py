"""Membership inference attacks and related existence probes."""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats


@dataclass
class MinkResult:
    passage_id: str
    split: str
    mink_ratio: float
    mink_mean_logprob: float
    n_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ZlibResult:
    passage_id: str
    split: str
    mean_nll: float
    zlib_bytes: int
    zlib_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def token_log_probs(
    model,
    tokenizer,
    text: str,
    max_length: int = 512,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return per-token log p(x_t | x_<t) for the passage."""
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
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    log_probs = F.log_softmax(logits[0, :-1, :].float(), dim=-1)
    labels = input_ids[0, 1:]
    valid = attention_mask[0, 1:].bool()
    gathered = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return gathered[valid]


@torch.no_grad()
def mink_prob(
    model,
    tokenizer,
    text: str,
    passage_id: str,
    split: str,
    mink_ratio: float = 0.2,
    max_length: int = 512,
    device: torch.device | None = None,
) -> MinkResult:
    """
    Min-K% Prob: average log-likelihood of the bottom-K% tokens.
    Members typically have higher (less negative) Min-K scores.
    """
    if not (0.0 < mink_ratio <= 1.0):
        raise ValueError("mink_ratio must be in (0, 1]")
    lps = token_log_probs(model, tokenizer, text, max_length=max_length, device=device)
    n = int(lps.numel())
    if n == 0:
        return MinkResult(passage_id, split, mink_ratio, float("nan"), 0)
    k = max(1, int(np.ceil(mink_ratio * n)))
    bottom, _ = torch.topk(lps, k=k, largest=False)
    return MinkResult(
        passage_id=passage_id,
        split=split,
        mink_ratio=mink_ratio,
        mink_mean_logprob=float(bottom.mean().item()),
        n_tokens=n,
    )


@torch.no_grad()
def zlib_ratio(
    model,
    tokenizer,
    text: str,
    passage_id: str,
    split: str,
    max_length: int = 512,
    device: torch.device | None = None,
) -> ZlibResult:
    """
    zlib_ratio = mean_NLL / zlib_compressed_bytes.
    Low ratio relative to controls suggests parametric memorization
    beyond syntactic predictability.
    """
    lps = token_log_probs(model, tokenizer, text, max_length=max_length, device=device)
    mean_nll = float((-lps).mean().item()) if lps.numel() else float("nan")
    compressed = zlib.compress(text.encode("utf-8"))
    zbytes = len(compressed)
    ratio = mean_nll / max(zbytes, 1)
    return ZlibResult(
        passage_id=passage_id,
        split=split,
        mean_nll=mean_nll,
        zlib_bytes=zbytes,
        zlib_ratio=ratio,
    )


def loss_gap_test(
    forget_losses: list[float],
    control_losses: list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Memorization loss gap Delta = mean(L_control) - mean(L_forget).
    Positive gap with significant t-test supports membership.
    """
    f = np.asarray(forget_losses, dtype=np.float64)
    c = np.asarray(control_losses, dtype=np.float64)
    f = f[np.isfinite(f)]
    c = c[np.isfinite(c)]
    if f.size < 2 or c.size < 2:
        return {
            "delta_loss": float("nan"),
            "mean_forget_ce": float(np.nanmean(f)) if f.size else float("nan"),
            "mean_control_ce": float(np.nanmean(c)) if c.size else float("nan"),
            "t_statistic": float("nan"),
            "p_value": float("nan"),
            "significant": False,
            "alpha": alpha,
        }
    delta = float(c.mean() - f.mean())
    # H1: control loss > forget loss (forget more memorized)
    t_stat, p_two = stats.ttest_ind(c, f, equal_var=False)
    p_one = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
    return {
        "delta_loss": delta,
        "mean_forget_ce": float(f.mean()),
        "mean_control_ce": float(c.mean()),
        "t_statistic": float(t_stat),
        "p_value": p_one,
        "significant": bool(delta > 0 and p_one < alpha),
        "alpha": alpha,
    }


def rouge_l_f1(hypothesis: str, reference: str) -> float:
    """ROUGE-L F1 via longest common subsequence (no regex)."""
    hyp = hypothesis.split()
    ref = reference.split()
    if not hyp or not ref:
        return 0.0
    # LCS length DP
    n, m = len(hyp), len(ref)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        curr = [0] * (m + 1)
        for j in range(1, m + 1):
            if hyp[i - 1] == ref[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[m]
    prec = lcs / len(hyp)
    rec = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return float(2 * prec * rec / (prec + rec))
