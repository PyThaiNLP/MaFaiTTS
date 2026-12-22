#!/usr/bin/env python3
"""MaFaiTTS CLI: 48 kHz Native Thai/English Voice Design + Zero-Shot Voice Cloning + AutoEval."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf
from voxcpm import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_instruct_targets(instruct: str) -> dict[str, Any]:
    s = instruct.lower()
    exp_whisper = any(k in s for k in ["กระซิบ", "whisper", "breathy", "hushed"])
    teen_kw = ["มัธยมปลาย", "ม.ปลาย", "มัธยม", "วัยรุ่น", "high school", "teen"]
    child_kw = ["เด็ก", "child", "boy", "girl", "kid", "ประถม", "ตัวเล็ก", "หนูน้อย"]
    male_kw = ["ผู้ชาย", "ชาย", "คุณตา", "คุณปู่", "ลุง", "พ่อ", "หนุ่ม", "ชายชรา", "พระเอก", "male", "man", "gentleman", "grandfather", "grandpa"]
    female_kw = ["ผู้หญิง", "หญิง", "คุณยาย", "คุณย่า", "ป้า", "แม่", "สาว", "หญิงชรา", "นางเอก", "female", "woman", "lady", "grandmother", "grandma"]

    is_teen = any(k in s for k in teen_kw)
    is_child = any(k in s for k in child_kw) and not is_teen
    is_female = any(k in s for k in female_kw)
    is_male = any(k in s for k in male_kw) and not (
        is_female and not any(k in s for k in ["ผู้ชาย", "ชายชรา", "คุณตา", "คุณปู่", "พระเอก", "male", "gentleman", "grandfather", "grandpa"])
    )

    exp_class = "child" if is_child else ("male" if is_male else ("female" if is_female else None))
    elderly_kw = ["ชรา", "สูงอายุ", "อายุมาก", "คุณตา", "คุณยาย", "คุณปู่", "คุณย่า", "elderly", "old", "senior", "grandfather", "grandmother"]
    middle_kw = ["วัยกลางคน", "middle-aged", "mature", "ลุง", "ป้า"]
    target_age = (5.0, 18.0) if is_child else ((15.0, 26.0) if is_teen else ((45.0, 85.0) if any(k in s for k in elderly_kw) else ((32.0, 60.0) if any(k in s for k in middle_kw) else None)))

    deep_kw = ["ทุ้ม", "ต่ำ", "นุ่มลึก", "deep", "low-pitched", "baritone", "bass"]
    high_kw = ["แหลม", "เสียงใส", "สูง", "อนิเมะ", "น่ารักสดใส", "high-pitched", "bright", "anime"]
    pitch_pref = "low" if any(k in s for k in deep_kw) else ("high" if any(k in s for k in high_kw) else None)

    return {"exp_class": exp_class, "exp_whisper": exp_whisper, "target_age": target_age, "pitch_pref": pitch_pref}


def score_candidate(metrics: dict[str, Any], targets: dict[str, Any]) -> float:
    score = 0.0
    exp_cls = targets.get("exp_class")
    if exp_cls is not None:
        if metrics["pred_class"] == exp_cls:
            score += 4.0
        score += 1.5 * float(metrics.get(f"p_{exp_cls}", 0.0))
    exp_wh = targets.get("exp_whisper", False)
    if metrics["is_whisper"] == exp_wh:
        score += 2.0
    age_rng = targets.get("target_age")
    if age_rng is not None:
        lo, hi = age_rng
        age = float(metrics.get("pred_age_years", 25.0))
        score += 1.5 if lo <= age <= hi else -min(1.5, min(abs(age - lo), abs(age - hi)) / 20.0)
    f0 = float(metrics.get("f0_median_hz", 0.0))
    if f0 > 0:
        if targets.get("pitch_pref") == "low" and f0 < 175.0:
            score += 0.8
        elif targets.get("pitch_pref") == "high" and f0 > 260.0:
            score += 0.8
    score += 0.6 * float(metrics.get("utmos", 2.5)) - 3.0 * float(metrics.get("cer", 0.25))
    return round(score, 4)


def main():
    parser = argparse.ArgumentParser(description="MaFaiTTS: 48 kHz Native Thai Voice Design & Voice Cloning CLI")
    parser.add_argument("--model", type=str, default="pythainlp/MaFaiTTS-v1", help="HF repo ID or local merged model path")
    parser.add_argument("--lora-dir", type=Path, default=None, help="Optional LoRA checkpoint dir (if using base openbmb/VoxCPM2)")
    parser.add_argument("--instruct", type=str, default="", help="Native Thai or English voice description")
    parser.add_argument("--text", type=str, required=True, help="Thai text to synthesize")
    parser.add_argument("--ref-wav", type=Path, default=None, help="Reference WAV for zero-shot / cross-lingual voice cloning")
    parser.add_argument("--prompt-wav", type=Path, default=None, help="Continuation prompt WAV (requires --prompt-text)")
    parser.add_argument("--prompt-text", type=str, default=None, help="Transcript of --prompt-wav")
    parser.add_argument("-o", "--output", type=Path, default=Path("mafai_out.wav"))
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--timesteps", type=int, default=10)
    parser.add_argument("--best-of", type=int, default=1, help="Generate N candidates and pick the best via VoiceAutoEvaluator")
    parser.add_argument("--autoeval", action="store_true", help="Print AutoEval voice metrics")
    args = parser.parse_args()

    if args.lora_dir is not None:
        cfg_data = json.loads((args.lora_dir / "lora_config.json").read_text(encoding="utf-8"))
        tts = VoxCPM.from_pretrained(
            args.model,
            load_denoiser=False,
            optimize=False,
            lora_config=LoRAConfig(**cfg_data["lora_config"]),
            lora_weights_path=str(args.lora_dir / "lora_weights.safetensors"),
        )
    else:
        tts = VoxCPM.from_pretrained(args.model, load_denoiser=False, optimize=False)

    sr = tts.tts_model.sample_rate
    args.output.parent.mkdir(parents=True, exist_ok=True)

    gen_text = f"({args.instruct}){args.text}" if args.instruct.strip() else args.text
    gen_kwargs: dict[str, Any] = {"text": gen_text, "cfg_value": args.cfg_value, "inference_timesteps": args.timesteps}
    if args.ref_wav is not None:
        gen_kwargs["reference_wav_path"] = str(args.ref_wav)
    if args.prompt_wav is not None and args.prompt_text is not None:
        gen_kwargs["prompt_wav_path"] = str(args.prompt_wav)
        gen_kwargs["prompt_text"] = args.prompt_text

    if not (args.autoeval or args.best_of > 1):
        wav = tts.generate(**gen_kwargs)
        sf.write(str(args.output), wav, sr)
        print(f"Saved {args.output} ({len(wav)/sr:.2f}s @ {sr} Hz)")
        return

    from mafai_tts.autoeval import VoiceAutoEvaluator

    evaluator = VoiceAutoEvaluator(device="cuda:0")
    targets = parse_instruct_targets(args.instruct) if args.instruct.strip() else {}
    best_score, best_wav, best_metrics = -1e9, None, None

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(args.best_of):
            wav = tts.generate(**gen_kwargs)
            tmp_wav = Path(tmpdir) / f"cand_{i}.wav"
            sf.write(str(tmp_wav), wav, sr)
            m = evaluator.evaluate_wav(tmp_wav, ref_text=args.text)
            sc = score_candidate(m, targets)
            print(
                f"  [cand {i+1}/{args.best_of}] score={sc:6.3f} | cls={m['pred_class']:6s} "
                f"(F={m['p_female']:.2f},M={m['p_male']:.2f},C={m['p_child']:.2f}) | "
                f"age={m['pred_age_years']:4.1f}y | F0={m['f0_median_hz']:5.1f}Hz | "
                f"whisp={str(m['is_whisper']):5s} | UTMOS={m['utmos']:.2f} | CER={m['cer']:.3f}"
            )
            if sc > best_score:
                best_score, best_wav, best_metrics = sc, wav, m

    sf.write(str(args.output), best_wav, sr)
    print(f"Saved BEST -> {args.output} ({len(best_wav)/sr:.2f}s @ {sr} Hz)")


if __name__ == "__main__":
    main()
