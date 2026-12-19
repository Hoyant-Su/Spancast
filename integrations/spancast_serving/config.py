"""Hugging Face compatible configuration schema for Spancast."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


REQUIRED_CONFIG_KEYS = (
    "vocab_size",
    "layers",
    "width",
    "heads",
    "head_dim",
    "channel_op",
    "gsc_group_dim",
    "gsc_prefix_groups",
    "gsc_decoder_groups",
    "decoder_heads",
    "decoder_cells",
    "stage0_depth",
    "stage1_depth",
    "stage2_depth",
    "rope_base",
    "norm_eps",
    "init_std",
    "draft_capacity",
    "deep_skip_init",
    "chunk_size",
    "chunk_overlap",
    "all_layers_init_logit",
    "phase_scale",
    "log_freq_min",
    "log_freq_max",
    "log_gamma_min",
    "log_gamma_max",
    "gamma_init",
    "null_bias_init",
    "beta_init_min",
    "beta_init_max",
    "m1_init_scale",
    "m2_init_scale",
    "ma_init_scale",
)


@dataclass
class SpancastConfig:
    """Explicit, JSON-serializable architecture configuration for Spancast."""

    vocab_size: int
    layers: int
    width: int
    heads: int
    head_dim: int
    channel_op: str
    gsc_group_dim: int
    gsc_prefix_groups: int
    gsc_decoder_groups: int
    decoder_heads: int
    decoder_cells: int
    stage0_depth: int
    stage1_depth: int
    stage2_depth: int
    rope_base: float
    norm_eps: float
    init_std: float
    draft_capacity: int
    deep_skip_init: float
    chunk_size: int
    chunk_overlap: int
    all_layers_init_logit: float
    phase_scale: float
    log_freq_min: float
    log_freq_max: float
    log_gamma_min: float
    log_gamma_max: float
    gamma_init: float
    null_bias_init: float
    beta_init_min: float
    beta_init_max: float
    m1_init_scale: float
    m2_init_scale: float
    ma_init_scale: float
    model_type: str = "spancast"
    architectures: list[str] = field(default_factory=lambda: ["SpancastModel"])
    use_cross_mix: bool = True
    use_all_layers: bool = True
    use_dyn_obs: bool = True
    std_attn: bool = False
    alpha_zero: bool = False
    mid_wave: int = -1
    torch_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.heads * self.head_dim != self.width:
            raise ValueError(
                f"Invalid SpancastConfig: heads ({self.heads}) * head_dim ({self.head_dim}) != width ({self.width})"
            )
        if self.channel_op != "grouped_state_channel":
            raise ValueError(f"Unsupported channel_op for SpancastConfig: {self.channel_op!r}")
        if self.vocab_size <= 0 or self.draft_capacity <= 0:
            raise ValueError("vocab_size and draft_capacity must be positive integers")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpancastConfig":
        missing = [k for k in REQUIRED_CONFIG_KEYS if k not in data]
        if missing:
            raise KeyError(f"SpancastConfig missing required fields: {missing}")
        known = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "SpancastConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_yaml_pair(cls, model_yaml: str | Path, defaults_yaml: str | Path, vocab_size: int) -> "SpancastConfig":
        import yaml

        merged: dict[str, Any] = {}
        with open(defaults_yaml, encoding="utf-8") as f:
            merged.update(yaml.safe_load(f))
        with open(model_yaml, encoding="utf-8") as f:
            merged.update(yaml.safe_load(f))
        merged["vocab_size"] = int(vocab_size)
        return cls.from_dict(merged)
