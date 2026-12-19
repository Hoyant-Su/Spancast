"""vLLM `SpeculatorConfig` subclass for Spancast (supports both zero-patch Span and 127-node Tree modes)."""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

try:
    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig as _BaseSpeculatorConfig
except ImportError:
    class _BaseSpeculatorConfig:  # type: ignore[no-redef]
        base_method: ClassVar[str | None] = None
        speculator_class: ClassVar[str | None] = None
        supported_options: ClassVar[frozenset[str]] = frozenset()
        uses_target_hidden_states: ClassVar[bool] = False
        prefer_dense_token_history: ClassVar[bool] = False
        proposes_draft_tokens: ClassVar[bool] = True
        adaptive_verification_uses_draft_logits: ClassVar[bool] = True
        parallel_drafting: ClassVar[bool] = False
        draft_has_own_vocab: ClassVar[bool] = False


if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class SpancastSpeculatorConfig(_BaseSpeculatorConfig):
    """Out-of-tree `SpeculatorConfig` for target-agnostic Spancast drafting.

    Registered under method name `"spancast"` via `register_speculative_method`.
    Supports:
      - `speculator_options={"mode": "span"}` (default): Zero monkey-patches; stock vLLM
        attention + RejectionSampler + CUDA-Graphed Stage-0 parallel span (~0.78 ms H100).
      - `speculator_options={"mode": "tree", "branches": 16}`: Full 127-node Masked Parallel
        Tree Decoding (~2.25 ms H100, paper headline tau ~ 7.80 & 3-5x speedup).
    """

    base_method: ClassVar[str | None] = "spancast"
    speculator_class: ClassVar[str | None] = (
        "spancast_serving.vllm_plugin.speculator.SpancastSpeculator"
    )
    supported_options: ClassVar[frozenset[str]] = frozenset({"speculator_options"})
    uses_target_hidden_states: ClassVar[bool] = False
    prefer_dense_token_history: ClassVar[bool] = True
    proposes_draft_tokens: ClassVar[bool] = True
    adaptive_verification_uses_draft_logits: ClassVar[bool] = False
    parallel_drafting: ClassVar[bool] = True
    draft_has_own_vocab: ClassVar[bool] = False

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        opts = dict(getattr(spec, "speculator_options", None) or {})
        mode = str(opts.get("mode", "span")).lower()
        if mode not in ("span", "tree", "auto"):
            raise ValueError(f"Spancast speculator_options.mode must be 'span', 'tree', or 'auto', got {mode!r}")
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = 127 if mode in ("tree", "auto") else 16
        if mode == "auto" and getattr(spec, "num_speculative_tokens_per_batch_size", None) is None:
            spec.num_speculative_tokens_per_batch_size = [(1, 1, 127), (2, 4, 32), (5, 8, 16), (9, 64, 8)]
        if spec.num_speculative_tokens < 1:
            raise ValueError(
                f"Spancast requires num_speculative_tokens >= 1, got {spec.num_speculative_tokens}"
            )
        if not spec.model:
            raise ValueError(
                "Spancast requires `speculative_config.model` pointing to a local HF export "
                "directory or Hugging Face repo id (e.g. 'Hoyant-Su/Spancast')."
            )
