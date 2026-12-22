#!/usr/bin/env python3
"""Step 8: Merge trained MaFaiTTS LM-Only LoRA into standalone VoxCPM2 weights (Voice Design + Voice Cloning)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description="Export standalone merged MaFaiTTS-v1 weights")
    parser.add_argument("--base-model", type=str, default="openbmb/VoxCPM2")
    parser.add_argument("--lora-dir", type=Path, default=Path("checkpoints/best"))
    parser.add_argument("--out-dir", type=Path, default=Path("hf_release/MaFaiTTS-v1"))
    args = parser.parse_args()

    base_dir = Path(snapshot_download(args.base_model))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config, tokenizer, and intact audiovae.pth (encoder + decoder preserved for Voice Cloning + Voice Design)
    for f in base_dir.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, args.out_dir / f.name)

    base_sd = load_file(str(base_dir / "model.safetensors"))
    lora_sd = load_file(str(args.lora_dir / "lora_weights.safetensors"))
    lora_cfg = json.loads((args.lora_dir / "lora_config.json").read_text(encoding="utf-8"))["lora_config"]
    scaling = float(lora_cfg["alpha"]) / float(lora_cfg["r"])

    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            lora_pairs.setdefault(k[: -len(".lora_A")], {})["A"] = v
        elif k.endswith(".lora_B"):
            lora_pairs.setdefault(k[: -len(".lora_B")], {})["B"] = v

    for prefix, pair in lora_pairs.items():
        w_key = f"{prefix}.weight"
        orig_dtype = base_sd[w_key].dtype
        delta = (pair["B"].float() @ pair["A"].float()) * scaling
        base_sd[w_key] = (base_sd[w_key].float() + delta).to(orig_dtype)

    save_file(base_sd, str(args.out_dir / "model.safetensors"))
    print(f"Merged {len(lora_pairs)} LoRA layers (scaling={scaling}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
