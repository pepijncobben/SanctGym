#!/usr/bin/env python3
"""Convert a verl FSDP actor checkpoint (world_size=1) to HuggingFace format.

Usage:
    python scripts/convert_fsdp_checkpoint.py \
        --ckpt_dir outputs/.../global_step_465/actor \
        --out_dir  outputs/.../global_step_465/actor/hf_model

The script is intentionally self-contained and does NOT import verl, so it
works in any environment with only torch + transformers installed.

What it does:
  1. Load model_world_size_1_rank_0.pt (the FSDP state dict)
  2. Unwrap any DTensor wrappers (world_size=1 → no sharding to reassemble)
  3. Load the HF model config from actor/huggingface/
  4. Instantiate the model, load state dict, save_pretrained()
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _unwrap_dtensor(v: torch.Tensor) -> torch.Tensor:
    """Strip DTensor wrapper if present (world_size=1 means no sharding)."""
    # DTensor stores the actual data in ._local_tensor
    if hasattr(v, "_local_tensor"):
        return v._local_tensor.contiguous()
    return v.contiguous()


def convert(ckpt_dir: Path, out_dir: Path) -> None:
    pt_path = ckpt_dir / "model_world_size_1_rank_0.pt"
    hf_config_dir = ckpt_dir / "huggingface"

    if not pt_path.exists():
        raise FileNotFoundError(pt_path)
    if not hf_config_dir.exists():
        raise FileNotFoundError(hf_config_dir)

    print(f"Loading state dict from {pt_path} …")
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    state_dict = {k: _unwrap_dtensor(v) for k, v in raw.items()}
    del raw
    print(f"  {len(state_dict)} parameter tensors loaded")

    print(f"Loading model config from {hf_config_dir} …")
    config = AutoConfig.from_pretrained(hf_config_dir)

    print("Instantiating model with empty weights …")
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        print(f"  WARNING: missing keys: {missing[:5]}")
    if unexpected:
        print(f"  WARNING: unexpected keys: {unexpected[:5]}")
    del state_dict

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving HuggingFace model to {out_dir} …")

    if getattr(model.config, "tie_word_embeddings", False):
        # Untie embeddings: save_pretrained skips lm_head.weight when tied, but
        # GGUF converters (e.g. Ollama) need it explicitly present in the file.
        # We build the state dict manually to force both tensors to be written.
        from safetensors.torch import save_file
        sd = model.state_dict()
        # Clone lm_head.weight so safetensors sees two distinct tensors
        sd["lm_head.weight"] = model.model.embed_tokens.weight.detach().clone().contiguous()
        save_file(sd, out_dir / "model.safetensors")
        model.config.tie_word_embeddings = False
        model.config.save_pretrained(out_dir)
        # Save generation config if present
        try:
            model.generation_config.save_pretrained(out_dir)
        except Exception:
            pass
    else:
        model.save_pretrained(out_dir, safe_serialization=True)

    print("Copying tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(hf_config_dir)
    tokenizer.save_pretrained(out_dir)

    print(f"Done → {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert verl FSDP checkpoint to HuggingFace format.")
    parser.add_argument("--ckpt_dir", type=Path, required=True, help="Path to actor/ checkpoint dir")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory for HF model")
    args = parser.parse_args()
    convert(args.ckpt_dir, args.out_dir)


if __name__ == "__main__":
    main()
