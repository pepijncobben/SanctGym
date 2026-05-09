#!/usr/bin/env python3
"""Generalised FSDP2 → HuggingFace converter that auto-detects world_size.

Same logic as scripts/convert_fsdp2_checkpoint.py but works for any
world_size N (not just 2). Detects N from filenames, loads all N rank
shards, concatenates along dim=0, then absorbs LoRA into base layers and
saves as HF safetensors with explicit lm_head.weight (Qwen3 tied-embedding
fix from the original converter).

Usage:
    python scripts/convert_fsdp_checkpoint_general.py \\
        --ckpt_dir outputs/<exp>/global_step_<N>/actor \\
        --out_dir  outputs/<exp>/global_step_<N>/actor/hf_model
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from tqdm import tqdm


def _local(t):
    """Materialise a DTensor as a local tensor; pass through plain tensors."""
    if hasattr(t, "to_local"):
        return t.to_local()
    return t


def _load_rank(path: Path) -> dict[str, torch.Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return {k: _local(v) for k, v in raw.items()}


def merge_shards(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """Auto-detect world_size, load all ranks, concatenate along dim=0."""
    files = sorted(ckpt_dir.glob("model_world_size_*_rank_*.pt"))
    if not files:
        raise FileNotFoundError(f"No model_world_size_*_rank_*.pt in {ckpt_dir}")
    m = re.match(r"model_world_size_(\d+)_rank_(\d+)\.pt", files[0].name)
    if not m:
        raise ValueError(f"Could not parse world_size from {files[0].name}")
    world_size = int(m.group(1))

    rank_files = [ckpt_dir / f"model_world_size_{world_size}_rank_{r}.pt" for r in range(world_size)]
    for f in rank_files:
        if not f.exists():
            raise FileNotFoundError(f"Missing rank file: {f}")

    print(f"Detected world_size={world_size}; loading {world_size} shards from {ckpt_dir}")
    ranks = [_load_rank(f) for f in rank_files]
    print(f"  Loaded all {world_size} rank state-dicts")

    key_set = set(ranks[0].keys())
    for i, r in enumerate(ranks[1:], start=1):
        assert set(r.keys()) == key_set, f"Key mismatch rank 0 vs rank {i}"

    merged: dict[str, torch.Tensor] = {}
    for k in tqdm(sorted(key_set), desc="Merging FSDP shards"):
        tensors = [r[k] for r in ranks]
        merged[k] = torch.cat(tensors, dim=0)

    del ranks
    return merged


def _lora_scale(state_dict: dict[str, torch.Tensor]) -> float:
    for k in state_dict:
        if "lora_A" in k:
            r = state_dict[k].shape[0]
            return 64.0 / r
    return 2.0


def merge_lora(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    scale = _lora_scale(state_dict)
    print(f"LoRA merge scale (alpha/r) = {scale:.4f}")

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}

    for k in state_dict:
        if "lora_A.default.weight" in k:
            prefix = k.replace(".lora_A.default.weight", "")
            lora_a[prefix] = state_dict[k]
        elif "lora_B.default.weight" in k:
            prefix = k.replace(".lora_B.default.weight", "")
            lora_b[prefix] = state_dict[k]

    lora_prefixes = set(lora_a.keys())
    assert lora_prefixes == set(lora_b.keys()), "lora_A vs lora_B prefix mismatch"
    print(f"  {len(lora_prefixes)} LoRA-adapted layers")

    clean: dict[str, torch.Tensor] = {}

    for k, v in tqdm(state_dict.items(), desc="Merging LoRA"):
        if "lora_A.default.weight" in k or "lora_B.default.weight" in k:
            continue
        if "base_layer.weight" in k:
            prefix = k.replace(".base_layer.weight", "")
            if prefix in lora_a:
                A = lora_a[prefix].float()
                B = lora_b[prefix].float()
                delta = scale * (B @ A)
                merged_w = v.float() + delta
                hf_key = (k.replace("base_model.model.", "")
                           .replace(".base_layer.weight", ".weight"))
                clean[hf_key] = merged_w.to(v.dtype)
                continue
        if "base_layer.bias" in k:
            hf_key = (k.replace("base_model.model.", "")
                       .replace(".base_layer.bias", ".bias"))
            clean[hf_key] = v
            continue
        # Fallback: plain key, drop the base_model.model. prefix if present
        hf_key = k.replace("base_model.model.", "")
        clean[hf_key] = v

    return clean


def save_hf_model(state_dict: dict[str, torch.Tensor], hf_subdir: Path, out_dir: Path) -> None:
    """Save merged state dict + tokenizer/config from the verl huggingface/ subdir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config + tokenizer files from the checkpoint's huggingface/ subdir
    if hf_subdir.exists():
        for fp in hf_subdir.iterdir():
            shutil.copy(fp, out_dir / fp.name)
        print(f"Copied {len(list(hf_subdir.iterdir()))} tokenizer/config files from {hf_subdir}")

    # Tied-embeddings fix for Qwen3: write lm_head.weight explicitly
    # (save_pretrained omits it when tie_word_embeddings=True; downstream
    # GGUF / vLLM loaders need it as an explicit tensor.)
    config_path = out_dir / "config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        if cfg.get("tie_word_embeddings"):
            embed_key = "model.embed_tokens.weight"
            if embed_key in state_dict and "lm_head.weight" not in state_dict:
                state_dict["lm_head.weight"] = state_dict[embed_key].clone()
                print("  Wrote lm_head.weight explicitly (tied-embeddings fix)")

    # Instantiate model from config (uses out_dir/config.json), then load
    # the merged state_dict and save_pretrained as safetensors.
    print(f"Instantiating model from config + loading merged weights...")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(out_dir)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  WARNING: {len(missing)} missing keys, e.g. {missing[:3]}")
    if unexpected:
        print(f"  WARNING: {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(out_dir).save_pretrained(out_dir)
    print(f"Saved HF model + tokenizer to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt_dir", type=Path, required=True,
                        help="Path to actor/ checkpoint dir (contains model_world_size_*_rank_*.pt)")
    parser.add_argument("--out_dir", type=Path, required=True,
                        help="Output directory for merged HF model")
    args = parser.parse_args()

    ckpt_dir = args.ckpt_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    hf_subdir = ckpt_dir / "huggingface"

    print(f"=== merge FSDP shards ===")
    state_dict = merge_shards(ckpt_dir)
    print(f"  {len(state_dict)} merged tensors")

    print(f"=== absorb LoRA ===")
    state_dict = merge_lora(state_dict)
    print(f"  {len(state_dict)} tensors after LoRA merge")

    print(f"=== save HF model ===")
    save_hf_model(state_dict, hf_subdir, out_dir)
    print(f"DONE → {out_dir}")


if __name__ == "__main__":
    main()
