"""Drafter architecture registry for Spancast inference."""
from algo.spancast.model import SpancastDrafter

ARCHITECTURES = {
    "spancast": SpancastDrafter,
}
