"""vLLM speculative decoding plugin for Spancast."""
from spancast_serving.vllm_plugin.config import SpancastSpeculatorConfig
from spancast_serving.vllm_plugin.plugin import register, spancast_speculative_config
from spancast_serving.vllm_plugin.speculator import SpancastSpeculator

__all__ = [
    "SpancastSpeculator",
    "SpancastSpeculatorConfig",
    "register",
    "spancast_speculative_config",
]
