"""Export a Spancast checkpoint (`.pt` + YAML + tokenizer) to standard Hugging Face format.

Produces:
  - config.json         (SpancastConfig schema, model_type="spancast")
  - model.safetensors   (exact tensor bit-for-bit copy, zero legacy paths)
  - tokenizer.json      (exact copy of drafter_tokenizer.json)
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from spancast_serving.config import SpancastConfig
from spancast_serving.modeling import SpancastModel


def export_spancast_to_hf(
    checkpoint_pt: str | Path,
    model_yaml: str | Path,
    defaults_yaml: str | Path,
    tokenizer_json: str | Path,
    output_dir: str | Path,
    *,
    verify: bool = True,
) -> Path:
    ckpt_path = Path(checkpoint_pt)
    tok_path = Path(tokenizer_json)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(tok_path))
    cfg = SpancastConfig.from_yaml_pair(model_yaml, defaults_yaml, vocab_size=tok.get_vocab_size())

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    clean_state = {k: v.detach().contiguous().cpu() for k, v in state.items()}

    # Validate strict schema match before writing anything
    probe = SpancastModel(cfg)
    probe.load_state_dict(clean_state, strict=True)

    cfg.save_json(out_dir / "config.json")
    save_file(clean_state, str(out_dir / "model.safetensors"), metadata={"format": "pt", "architecture": "spancast"})
    shutil.copy2(tok_path, out_dir / "tokenizer.json")

    if verify:
        reloaded = load_file(str(out_dir / "model.safetensors"), device="cpu")
        if set(reloaded.keys()) != set(clean_state.keys()):
            raise RuntimeError("Exported safetensors key set differs from source checkpoint")
        for k, orig_t in clean_state.items():
            if not torch.equal(orig_t, reloaded[k]):
                raise RuntimeError(f"Bitwise mismatch after safetensors round-trip on tensor {k}")
        # Verify full from_pretrained round-trip
        loaded_model = SpancastModel.from_pretrained(out_dir, device="cpu", dtype=torch.bfloat16)
        if sum(p.numel() for p in loaded_model.parameters()) != sum(t.numel() for t in clean_state.values()):
            raise RuntimeError("Parameter count mismatch after SpancastModel.from_pretrained")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Spancast checkpoint to Hugging Face safetensors format.")
    parser.add_argument("--checkpoint", required=True, help="Path to step_72000.pt")
    parser.add_argument("--model-yaml", required=True, help="Path to spancast_98m.yaml")
    parser.add_argument("--defaults-yaml", required=True, help="Path to spancast_defaults.yaml")
    parser.add_argument("--tokenizer", required=True, help="Path to drafter_tokenizer.json")
    parser.add_argument("--output-dir", required=True, help="Output directory for HF bundle")
    args = parser.parse_args()

    out = export_spancast_to_hf(
        args.checkpoint,
        args.model_yaml,
        args.defaults_yaml,
        args.tokenizer,
        args.output_dir,
        verify=True,
    )
    print(f"Verified HF export complete: {out}")


if __name__ == "__main__":
    main()
