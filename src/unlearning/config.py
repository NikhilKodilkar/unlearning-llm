"""Configuration loading from YAML + environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _as_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _resolve_dtype(name: str):
    import torch

    key = name.strip().lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported TORCH_DTYPE: {name}")
    return mapping[key]


@dataclass
class EarlyStopConfig:
    enabled: bool = True
    forget_ce_min: float = 4.0
    forget_entropy_min: float = 2.0
    forget_entropy_max: float = 3.5
    retain_ce_max_delta: float = 0.25
    # One-sided (legacy): allow PPL decreases; only fail if increase exceeds this %
    max_retain_ppl_increase_pct: float = 2.0
    # Two-sided: |ΔPPL_heldout| must stay within this % for early-stop / success
    max_retain_ppl_abs_shift_pct: float = 2.0
    # If True, early-stop and retain_ppl_delta_ok use |ΔPPL| ≤ abs_shift
    two_sided_retain_ppl: bool = True


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    init_method: str = "kaiming_zero"


@dataclass
class UnlearningConfig:
    epochs: int = 5
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    max_grad_norm: float = 1.0
    lambda_retain: float = 1.0
    lambda_kl: float = 1.0
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)
    log_every_steps: int = 1
    seed: int = 42


@dataclass
class IngestionThresholds:
    rouge_l_min: float = 0.35
    require_mink_forget_gt_control: bool = True
    require_zlib_forget_lt_control: bool = True
    require_significant_loss_gap: bool = True
    min_tests_passing: int = 3


@dataclass
class AuditConfig:
    prefix_tokens: int = 50
    suffix_tokens: int = 50
    mink_ratio: float = 0.2
    loss_gap_alpha: float = 0.05
    temperature: float = 0.0
    do_sample: bool = False
    max_new_tokens: int = 50
    ingestion: IngestionThresholds = field(default_factory=IngestionThresholds)


@dataclass
class AppConfig:
    model_id: str
    torch_dtype_name: str
    device: str
    trust_remote_code: bool
    gradient_checkpointing: bool
    max_seq_length: int
    lora: LoRAConfig
    unlearning: UnlearningConfig
    audit: AuditConfig
    forget_path: Path
    retain_path: Path
    retain_train_path: Path
    retain_eval_path: Path
    control_path: Path
    semantic_probes_path: Path
    output_dir: Path
    adapter_dir: Path
    metrics_dir: Path
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def torch_dtype(self):
        return _resolve_dtype(self.torch_dtype_name)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    load_dotenv(PROJECT_ROOT / ".env")

    path = _as_path(config_path or "configs/default.yaml")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    model = raw["model"]
    paths = raw["paths"]
    data = raw["data"]
    early = raw["unlearning"].get("early_stop", {})

    lora = LoRAConfig(**raw["lora"])
    unlearning = UnlearningConfig(
        epochs=raw["unlearning"]["epochs"],
        batch_size=raw["unlearning"]["batch_size"],
        gradient_accumulation_steps=raw["unlearning"]["gradient_accumulation_steps"],
        learning_rate=float(raw["unlearning"]["learning_rate"]),
        max_grad_norm=float(raw["unlearning"]["max_grad_norm"]),
        lambda_retain=float(raw["unlearning"]["lambda_retain"]),
        lambda_kl=float(raw["unlearning"]["lambda_kl"]),
        early_stop=EarlyStopConfig(**early),
        log_every_steps=int(raw["unlearning"]["log_every_steps"]),
        seed=int(raw["unlearning"]["seed"]),
    )
    audit_raw = dict(raw["audit"])
    ingestion_raw = audit_raw.pop("ingestion", {})
    audit = AuditConfig(
        **audit_raw,
        ingestion=IngestionThresholds(**ingestion_raw),
    )

    retain_train = _as_path(
        data.get("retain_train_path") or data.get("retain_path") or "data/retain_train.jsonl"
    )
    retain_eval = _as_path(data.get("retain_eval_path") or "data/retain_eval.jsonl")
    retain_alias = _as_path(data.get("retain_path") or retain_train)

    return AppConfig(
        model_id=os.getenv(model["model_id_env"], "Qwen/Qwen3.5-4B"),
        torch_dtype_name=os.getenv(model["torch_dtype_env"], "bfloat16"),
        device=os.getenv(model["device_env"], "auto"),
        trust_remote_code=bool(model.get("trust_remote_code", True)),
        gradient_checkpointing=bool(model.get("gradient_checkpointing", True)),
        max_seq_length=int(model.get("max_seq_length", 512)),
        lora=lora,
        unlearning=unlearning,
        audit=audit,
        forget_path=_as_path(data["forget_path"]),
        retain_path=retain_alias,
        retain_train_path=retain_train,
        retain_eval_path=retain_eval,
        control_path=_as_path(data["control_path"]),
        semantic_probes_path=_as_path(
            data.get("semantic_probes_path") or "data/semantic_probes.jsonl"
        ),
        output_dir=_as_path(os.getenv(paths["output_dir_env"], "outputs")),
        adapter_dir=_as_path(os.getenv(paths["adapter_dir_env"], "outputs/adapters")),
        metrics_dir=_as_path(os.getenv(paths["metrics_dir_env"], "outputs/metrics")),
        raw=raw,
    )
