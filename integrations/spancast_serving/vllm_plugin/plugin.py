"""vLLM out-of-tree plugin entry point (`vllm.general_plugins`) for Spancast.

Supports zero-wrapper `vllm serve ... --speculative-config '{"method":"spancast",...}'`
and `vllm.LLM(..., speculative_config={"method":"spancast",...})` across:
  - Upstream vLLM main (`> 0.32`) via native `register_speculative_method("spancast", ...)`
  - vLLM `0.32.x` via an automatic, multiprocess-safe compatibility hook loaded through
    `vllm.general_plugins` (zero edits to vLLM source files).
"""
from __future__ import annotations

import json
import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)

_SPANCAST_SPEC_PREFIX = "spancast_serving.vllm_plugin.speculator.SpancastSpeculator"
_LEGACY_OPTIONS: dict[str, Any] = {}
_LEGACY_SHIM_APPLIED = False


def encode_legacy_model_spec(model: str, opts: dict[str, Any]) -> str:
    """Encode Spancast model path + options into a pickle/ZMQ-safe string for vLLM 0.32."""
    payload = {"model": str(model), **opts}
    return f"{_SPANCAST_SPEC_PREFIX}?{json.dumps(payload, separators=(',', ':'), sort_keys=True)}"


def decode_legacy_model_spec(spec_model: str | None) -> dict[str, Any]:
    """Decode Spancast model path + options from a vLLM 0.32 `custom_class` spec string."""
    if not spec_model:
        return dict(_LEGACY_OPTIONS)
    prefix = f"{_SPANCAST_SPEC_PREFIX}?"
    if spec_model.startswith(prefix):
        data = json.loads(spec_model[len(prefix) :])
        if not isinstance(data, dict):
            raise ValueError(f"Invalid encoded Spancast speculator options: {spec_model!r}")
        return data
    return dict(_LEGACY_OPTIONS)


def get_legacy_options() -> dict[str, Any]:
    return dict(_LEGACY_OPTIONS)


_DEFAULT_AUTO_SCHEDULE = [(1, 1, 127), (2, 8, 16), (9, 64, 8)]


def _normalize_spancast_dict(raw: dict[str, Any]) -> tuple[str, int, dict[str, Any], list[tuple[int, int, int]] | None]:
    model = raw.get("model")
    if not model:
        raise ValueError(
            "Spancast requires 'model' in speculative_config pointing to a Hugging Face "
            "repo id (e.g. 'Hoyant-Su/Spancast') or local HF export directory."
        )
    opts = dict(raw.get("speculator_options") or {})
    mode = str(opts.get("mode", "span")).lower()
    if mode not in ("span", "tree", "auto"):
        raise ValueError(f"Spancast mode must be 'span', 'tree', or 'auto', got {mode!r}")
    opts["mode"] = mode

    num_spec = raw.get("num_speculative_tokens")
    if num_spec is None:
        num_spec = 127 if mode in ("tree", "auto") else 16
    num_spec = int(num_spec)
    if num_spec < 1:
        raise ValueError(f"Spancast requires num_speculative_tokens >= 1, got {num_spec}")

    per_bs = raw.get("num_speculative_tokens_per_batch_size")
    if per_bs is None and mode == "auto":
        per_bs = list(_DEFAULT_AUTO_SCHEDULE)
    elif per_bs is not None:
        per_bs = [tuple(int(x) for x in row) for row in per_bs]

    if "branches" in opts:
        opts["branches"] = int(opts["branches"])
    if "drafter_horizon" in opts and opts["drafter_horizon"] is not None:
        opts["drafter_horizon"] = int(opts["drafter_horizon"])
    if "calibrate" in opts:
        opts["calibrate"] = bool(opts["calibrate"])
    if "resplit_tokens" in opts:
        opts["resplit_tokens"] = int(opts["resplit_tokens"])
    if "max_sessions" in opts:
        opts["max_sessions"] = int(opts["max_sessions"])
    if "use_rust_bridge" in opts:
        opts["use_rust_bridge"] = bool(opts["use_rust_bridge"])
    return str(model), num_spec, opts, per_bs


def _install_vllm_032_plugin_hooks() -> None:
    """Install idempotent multiprocess-safe hooks so `method='spancast'` works on vLLM 0.32.x."""
    global _LEGACY_SHIM_APPLIED
    if _LEGACY_SHIM_APPLIED:
        return

    import vllm.config.vllm as vc
    import vllm.engine.arg_utils as arg_utils
    import vllm.v1.worker.gpu.spec_decode as gpu_spec_decode

    orig_create_spec = arg_utils.EngineArgs.create_speculative_config

    def _create_spancast_spec_config(self, target_model_config, target_parallel_config):
        sc = self.speculative_config
        method = self.spec_method
        if isinstance(sc, dict) and method is None:
            method = sc.get("method")
        if isinstance(method, str) and method.lower() == "spancast":
            merged: dict[str, Any] = dict(sc) if isinstance(sc, dict) else {}
            if self.spec_method is not None:
                merged["method"] = self.spec_method
            if self.spec_model is not None:
                merged["model"] = self.spec_model
            if self.spec_tokens is not None:
                merged["num_speculative_tokens"] = self.spec_tokens
            # Normalize CLI hyphen keys before extraction
            merged = {k.replace("-", "_"): v for k, v in merged.items()}
            model_ref, num_spec, opts, per_bs = _normalize_spancast_dict(merged)
            rewritten = {
                k: v
                for k, v in merged.items()
                if k not in ("method", "model", "num_speculative_tokens", "speculator_options", "num_speculative_tokens_per_batch_size")
            }
            rewritten["method"] = "custom_class"
            rewritten["model"] = encode_legacy_model_spec(model_ref, opts)
            rewritten["num_speculative_tokens"] = num_spec
            if per_bs is not None:
                rewritten["num_speculative_tokens_per_batch_size"] = per_bs

            saved_sc = self.speculative_config
            saved_m, saved_mod, saved_tok = self.spec_method, self.spec_model, self.spec_tokens
            try:
                self.speculative_config = rewritten
                self.spec_method = None
                self.spec_model = None
                self.spec_tokens = None
                return orig_create_spec(self, target_model_config, target_parallel_config)
            finally:
                self.speculative_config = saved_sc
                self.spec_method = saved_m
                self.spec_model = saved_mod
                self.spec_tokens = saved_tok
        return orig_create_spec(self, target_model_config, target_parallel_config)

    arg_utils.EngineArgs.create_speculative_config = _create_spancast_spec_config

    orig_unsupported = vc.VllmConfig._get_v2_model_runner_unsupported_features

    def _v2_unsupported_with_spancast(self):
        unsupported = orig_unsupported(self)
        sc = self.speculative_config
        if sc is not None and sc.method == "custom_class" and _SPANCAST_SPEC_PREFIX in str(sc.model):
            return [u for u in unsupported if "custom_class" not in u]
        return unsupported

    vc.VllmConfig._get_v2_model_runner_unsupported_features = _v2_unsupported_with_spancast

    orig_init_spec = gpu_spec_decode.init_speculator

    def _init_spancast(vllm_config, device, req_states):
        sc = vllm_config.speculative_config
        if sc is not None and sc.method == "custom_class" and _SPANCAST_SPEC_PREFIX in str(sc.model):
            from spancast_serving.vllm_plugin.speculator import SpancastSpeculator

            return SpancastSpeculator(vllm_config, device, req_states)
        return orig_init_spec(vllm_config, device, req_states)

    gpu_spec_decode.init_speculator = _init_spancast
    mr_mod = sys.modules.get("vllm.v1.worker.gpu.model_runner")
    if mr_mod is not None and hasattr(mr_mod, "init_speculator"):
        mr_mod.init_speculator = _init_spancast

    _LEGACY_SHIM_APPLIED = True
    logger.info("Registered Spancast out-of-tree plugin hooks for vLLM 0.32 compatibility.")


def register() -> bool:
    """Register Spancast via vLLM's `vllm.general_plugins` entry point.

    Returns True if native `register_speculative_method` succeeded (upstream vLLM > 0.32),
    False when the automatic vLLM 0.32 compatibility hook was installed instead.
    """
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            register_speculative_method,
            registered_speculative_methods,
        )
    except ImportError:
        try:
            _install_vllm_032_plugin_hooks()
        except ImportError:
            logger.debug("vLLM is not installed; skipping plugin hook installation.")
        return False

    if "spancast" not in registered_speculative_methods():
        register_speculative_method(
            "spancast",
            "spancast_serving.vllm_plugin.config.SpancastSpeculatorConfig",
        )
    return True


def spancast_speculative_config(
    model: str,
    *,
    mode: str = "span",
    num_speculative_tokens: int | None = None,
    branches: int = 16,
    drafter_horizon: int | None = None,
    calibrate: bool = False,
    resplit_tokens: int = 4,
    max_sessions: int = 16,
    use_rust_bridge: bool = True,
) -> dict[str, Any]:
    """Return a `speculative_config` dict compatible with both upstream vLLM main and vLLM 0.32.

    Note: When `spancast-serving` is pip-installed, you can also pass
    `{"method": "spancast", "model": ..., "speculator_options": {"mode": "span" | "tree"}}`
    directly to `vllm serve --speculative-config` or `vllm.LLM(...)` without calling this helper.
    """
    mode = str(mode).lower()
    if mode not in ("span", "tree", "auto"):
        raise ValueError(f"mode must be 'span', 'tree', or 'auto', got {mode!r}")
    if num_speculative_tokens is None:
        num_speculative_tokens = 127 if mode in ("tree", "auto") else 16
    if drafter_horizon is None:
        drafter_horizon = 32 if mode in ("tree", "auto") else max(int(num_speculative_tokens), 16)

    opts = {
        "mode": mode,
        "branches": int(branches),
        "drafter_horizon": int(drafter_horizon),
        "calibrate": bool(calibrate),
        "resplit_tokens": int(resplit_tokens),
        "max_sessions": int(max_sessions),
        "use_rust_bridge": bool(use_rust_bridge),
    }

    if register():
        cfg: dict[str, Any] = {
            "method": "spancast",
            "model": str(model),
            "num_speculative_tokens": int(num_speculative_tokens),
            "speculator_options": opts,
        }
        if mode == "auto":
            cfg["num_speculative_tokens_per_batch_size"] = list(_DEFAULT_AUTO_SCHEDULE)
        return cfg

    _LEGACY_OPTIONS.clear()
    _LEGACY_OPTIONS.update(opts)
    _LEGACY_OPTIONS["model"] = str(model)
    cfg = {
        "method": "custom_class",
        "model": encode_legacy_model_spec(str(model), opts),
        "num_speculative_tokens": int(num_speculative_tokens),
    }
    if mode == "auto":
        cfg["num_speculative_tokens_per_batch_size"] = list(_DEFAULT_AUTO_SCHEDULE)
    return cfg
