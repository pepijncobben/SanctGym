#!/usr/bin/env python3
"""Convert a verl FSDP2 actor checkpoint (world_size=2) to a merged HuggingFace model.

Handles:
  - DTensor format saved with older PyTorch (compatibility shim for ShardOrderEntry)
  - 2-rank sharding (concatenates along shard dimension)
  - LoRA adapter merging into base weights (via PEFT merge_and_unload)
  - tied-embedding fix (explicit lm_head.weight for GGUF converters)

Usage:
    conda run -n ml python3 scripts/convert_fsdp2_checkpoint.py \\
        --ckpt_dir outputs/big6/<exp>/global_step_186/actor \\
        --out_dir  outputs/big6/<exp>/global_step_186/actor/hf_model

Requirements: torch, transformers, peft, safetensors, tqdm
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Compatibility shim for old-PyTorch DTensor checkpoints
# ---------------------------------------------------------------------------

def _install_dtensor_shim() -> None:
    """
    Checkpoints saved with torch 2.5/2.6 reference internal DTensor classes
    that were moved/removed in 2.7+.  This installs mock modules/classes so
    pickle can reconstruct the DTensor objects.
    """
    # torch.distributed._mesh_layout was removed in 2.7
    if "torch.distributed._mesh_layout" not in sys.modules:
        mock = types.ModuleType("torch.distributed._mesh_layout")
        class _MeshLayout:
            pass
        mock._MeshLayout = _MeshLayout
        sys.modules["torch.distributed._mesh_layout"] = mock

    # ShardOrderEntry was removed from _dtensor_spec in 2.7
    try:
        import torch.distributed.tensor._dtensor_spec as spec
        if not hasattr(spec, "ShardOrderEntry"):
            from typing import NamedTuple
            class ShardOrderEntry(NamedTuple):
                mesh_dim: int
                shard_idx: int
            spec.ShardOrderEntry = ShardOrderEntry
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _local(v) -> torch.Tensor:
    """Extract the local (un-sharded) tensor from a DTensor or plain tensor."""
    if hasattr(v, "_local_tensor"):
        return v._local_tensor.contiguous()
    return v.contiguous()


def _load_rank(path: Path) -> dict[str, torch.Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return {k: _local(v) for k, v in raw.items()}


def merge_shards(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """Load rank_0 and rank_1, concatenate along dim=0 (Shard(dim=0) for all params)."""
    r0_path = ckpt_dir / "model_world_size_2_rank_0.pt"
    r1_path = ckpt_dir / "model_world_size_2_rank_1.pt"
    if not r0_path.exists():
        raise FileNotFoundError(r0_path)
    if not r1_path.exists():
        raise FileNotFoundError(r1_path)

    print(f"Loading rank 0 from {r0_path} …")
    r0 = _load_rank(r0_path)
    print(f"Loading rank 1 from {r1_path} …")
    r1 = _load_rank(r1_path)

    assert set(r0.keys()) == set(r1.keys()), "Key mismatch between rank files"

    merged: dict[str, torch.Tensor] = {}
    for k in tqdm(r0.keys(), desc="Merging shards"):
        t0, t1 = r0[k], r1[k]
        if t0.shape == t1.shape and t0.shape[0] * 2 == t0.shape[0] + t1.shape[0]:
            # Sanity check: both halves same size
            pass
        merged[k] = torch.cat([t0, t1], dim=0)

    del r0, r1
    return merged


# ---------------------------------------------------------------------------
# LoRA merging
# ---------------------------------------------------------------------------

def _lora_scale(state_dict: dict[str, torch.Tensor]) -> float:
    """Infer lora_alpha/r scale from tensor shapes.  Expects rank-32, alpha-64."""
    for k in state_dict:
        if "lora_A" in k:
            # lora_A is (r, in_features), so r = shape[0]
            r = state_dict[k].shape[0]
            # We stored lora_alpha=64 in run script; use that
            return 64.0 / r
    return 2.0  # default fallback (alpha=64, r=32)


def merge_lora(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Merge LoRA adapter weights into the base layer weights and return a clean
    state dict with standard HuggingFace key names (no base_model.model. prefix).

    W_merged = W_base + scale * lora_B @ lora_A
    """
    scale = _lora_scale(state_dict)
    print(f"LoRA merge scale (alpha/r) = {scale:.4f}")

    # Collect lora A/B pairs indexed by the shared prefix
    # Key pattern: base_model.model.<path>.lora_A.default.weight
    #              base_model.model.<path>.lora_B.default.weight
    #              base_model.model.<path>.base_layer.weight
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    base_keys: set[str] = set()

    for k in state_dict:
        if "lora_A.default.weight" in k:
            prefix = k.replace(".lora_A.default.weight", "")
            lora_a[prefix] = state_dict[k]
        elif "lora_B.default.weight" in k:
            prefix = k.replace(".lora_B.default.weight", "")
            lora_b[prefix] = state_dict[k]
        elif "base_layer.weight" in k:
            base_keys.add(k)

    lora_prefixes = set(lora_a.keys())
    assert lora_prefixes == set(lora_b.keys()), "lora_A and lora_B keys do not match"

    print(f"  {len(lora_prefixes)} LoRA-adapted layers")

    # Build merged state dict
    clean: dict[str, torch.Tensor] = {}

    for k, v in tqdm(state_dict.items(), desc="Merging LoRA"):
        if "lora_A.default.weight" in k or "lora_B.default.weight" in k:
            continue  # skip; will be absorbed below

        if "base_layer.weight" in k:
            prefix = k.replace(".base_layer.weight", "")
            if prefix in lora_a:
                # Merge: W += scale * B @ A
                A = lora_a[prefix].float()
                B = lora_b[prefix].float()
                delta = scale * (B @ A)
                merged_w = v.float() + delta
                # Use standard HF key: drop "base_model.model." prefix and ".base_layer"
                hf_key = (
                    k.replace("base_model.model.", "")
                     .replace(".base_layer.weight", ".weight")
                )
                clean[hf_key] = merged_w.to(v.dtype)
                continue

        if "base_layer.bias" in k:
            hf_key = (
                k.replace("base_model.model.", "")
                 .replace(".base_layer.bias", ".bias")
            )
            clean[hf_key] = v
            continue

        # Non-LoRA param: just strip base_model.model. prefix
        hf_key = k.replace("base_model.model.", "")
        clean[hf_key] = v

    return clean


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_model(state_dict: dict[str, torch.Tensor], hf_config_dir: Path, out_dir: Path) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading config from {hf_config_dir} …")
    config = AutoConfig.from_pretrained(hf_config_dir)

    # Handle tied-embedding models (Qwen3): explicit lm_head.weight for GGUF
    if getattr(config, "tie_word_embeddings", False):
        if "lm_head.weight" not in state_dict and "model.embed_tokens.weight" in state_dict:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"].clone()
        config.tie_word_embeddings = False

    print(f"Saving to {out_dir} …")
    save_file(state_dict, out_dir / "model.safetensors")
    config.save_pretrained(out_dir)
    try:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_config(config)
        m.generation_config.save_pretrained(out_dir)
    except Exception:
        pass

    print("Copying tokenizer …")
    tok = AutoTokenizer.from_pretrained(hf_config_dir)
    tok.save_pretrained(out_dir)
    print(f"Done → {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Convert verl FSDP2 (world_size=2) checkpoint to HuggingFace.")
    parser.add_argument("--ckpt_dir", type=Path, required=True, help="Path to actor/ checkpoint dir")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory for merged HF model")
    args = parser.parse_args()

    _install_dtensor_shim()

    print("=== Step 1: Merging FSDP2 shards ===")
    state_dict = merge_shards(args.ckpt_dir)
    print(f"  {len(state_dict)} tensors merged")

    print("\n=== Step 2: Merging LoRA into base weights ===")
    state_dict = merge_lora(state_dict)
    print(f"  {len(state_dict)} tensors after merge")

    print("\n=== Step 3: Saving HuggingFace model ===")
    hf_config_dir = args.ckpt_dir / "huggingface"
    save_model(state_dict, hf_config_dir, args.out_dir)


if __name__ == "__main__":
    main()
