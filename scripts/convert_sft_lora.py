#!/usr/bin/env python3
"""Convert verl SFT FSDP1 LoRA checkpoint → merged HF safetensors.

Usage (on pod):
    python3 scripts/convert_sft_lora.py \
        --ckpt outputs/sft-gtharmbench/global_step_6 \
        --out  outputs/sft-gtharmbench/hf_model \
        --base Qwen/Qwen3.5-4B
"""
import argparse, shutil, torch
from pathlib import Path
from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer
from peft import get_peft_model, LoraConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out",  type=Path, required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lora_rank",   type=int, default=32)
    ap.add_argument("--lora_alpha",  type=int, default=16)
    args = ap.parse_args()

    print(f"Base model : {args.base}")
    print(f"Checkpoint : {args.ckpt}")
    print(f"Output     : {args.out}")

    print("\n[1/5] Loading base model (bfloat16, cpu) ...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="cpu"
    )

    print("[2/5] Wrapping with LoRA ...")
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    print("[3/5] Loading checkpoint state dict ...")
    sd_path = args.ckpt / "model_world_size_1_rank_0.pt"
    sd = torch.load(sd_path, map_location="cpu", weights_only=False)
    print(f"      {len(sd)} keys in checkpoint")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  MISSING  ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"  UNEXPECTED ({len(unexpected)}): {unexpected[:5]}")
    if not missing and not unexpected:
        print("      State dict loaded cleanly (strict).")

    print("[4/5] Merging LoRA into base weights ...")
    model = model.merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    print("[5/5] Saving safetensors ...")
    model.save_pretrained(args.out, safe_serialization=True)

    # Tokenizer + config from base (the checkpoint huggingface/ dir has the same config)
    print("      Saving tokenizer ...")
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.save_pretrained(args.out)

    # Overwrite config with the one saved during training (has exact model params)
    hf_ckpt = args.ckpt / "huggingface"
    for fname in ("config.json", "generation_config.json"):
        src = hf_ckpt / fname
        if src.exists():
            shutil.copy(src, args.out / fname)

    print(f"\nDone. Model saved to: {args.out}")
    print("Files:")
    for f in sorted(args.out.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
