#!/usr/bin/env python3
"""v8 Pillar C: Pure 48 kHz VoxCPM2 Self-Distillation for Rare Ages, Emotions, Documentary, News & Anime (~7.0h)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import soundfile as sf
from voxcpm import VoxCPM

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from mafai_tts.autoeval import VoiceAutoEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("V8StylesDistill")

TEXT_POOL_PATH = Path("data/thai_text_pool.json")

PILLAR_C_ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "boy_child",
        "gender": "male",
        "age": "child",
        "style": "normal",
        "target_count": 260,
        "en_prompts": [
            "A cheerful 8-year-old boy with a bright, clear, high-pitched child voice speaking naturally",
            "A lively 7-year-old elementary school boy, high-pitched child voice, speaking clearly",
        ],
        "filter": lambda m: m["pred_class"] == "child" and m["f0_median_hz"] >= 235.0 and not m["is_whisper"] and m["cer"] <= 0.18,
    },
    {
        "id": "girl_child",
        "gender": "female",
        "age": "child",
        "style": "normal",
        "target_count": 260,
        "en_prompts": [
            "A cute 7-year-old little girl with a sweet, high-pitched child voice speaking clearly",
            "A cheerful 8-year-old elementary school girl, bright high-pitched child voice, speaking gently",
        ],
        "filter": lambda m: m["pred_class"] == "child" and m["f0_median_hz"] >= 235.0 and not m["is_whisper"] and m["cer"] <= 0.18,
    },
    {
        "id": "elderly_male",
        "gender": "male",
        "age": "elderly",
        "style": "normal",
        "target_count": 320,
        "en_prompts": [
            "A 70-year-old elderly grandfather with a warm, deep, slightly raspy voice speaking slowly",
            "An old elderly man in his seventies, gentle aged raspy male voice, warm storytelling pace",
        ],
        "filter": lambda m: m["pred_class"] == "male" and m["pred_age_years"] >= 44.0 and not m["is_whisper"] and m["cer"] <= 0.20,
    },
    {
        "id": "elderly_female",
        "gender": "female",
        "age": "elderly",
        "style": "normal",
        "target_count": 320,
        "en_prompts": [
            "A 70-year-old elderly grandmother with a warm, gentle, slightly aged female voice speaking slowly",
            "An old elderly woman in her seventies, kind grandmother voice, soft slow storytelling pace",
        ],
        "filter": lambda m: m["pred_class"] == "female" and m["pred_age_years"] >= 40.0 and not m["is_whisper"] and m["cer"] <= 0.20,
    },
    {
        "id": "deep_male_news",
        "gender": "male",
        "age": "middle-aged",
        "style": "news",
        "target_count": 360,
        "en_prompts": [
            "A middle-aged man with a deep, low-pitched, warm, resonant, serious, authoritative news anchor voice",
            "A 45-year-old mature man with a very deep baritone voice, formal and serious TV news broadcaster style",
        ],
        "filter": lambda m: m["pred_class"] == "male" and m["f0_median_hz"] <= 150.0 and m["pred_age_years"] >= 30.0 and not m["is_whisper"] and m["utmos"] >= 2.8 and m["cer"] <= 0.17,
    },
    {
        "id": "documentary_male",
        "gender": "male",
        "age": "middle-aged",
        "style": "documentary",
        "target_count": 320,
        "en_prompts": [
            "A calm, rich, resonant middle-aged male documentary narrator with a warm, deep, soothing voice speaking steadily",
            "A seasoned male nature documentary and podcast narrator, smooth baritone voice, thoughtful pace",
        ],
        "filter": lambda m: m["pred_class"] == "male" and m["f0_median_hz"] <= 155.0 and not m["is_whisper"] and m["utmos"] >= 2.8 and m["cer"] <= 0.17,
    },
    {
        "id": "documentary_female",
        "gender": "female",
        "age": "middle-aged",
        "style": "documentary",
        "target_count": 300,
        "en_prompts": [
            "A calm, warm, articulate middle-aged female documentary narrator with a smooth, soothing voice speaking steadily",
            "A professional female audiobook and documentary narrator, rich warm voice, clear measured pace",
        ],
        "filter": lambda m: m["pred_class"] == "female" and not m["is_whisper"] and m["utmos"] >= 2.8 and m["cer"] <= 0.17,
    },
    {
        "id": "angry_male",
        "gender": "male",
        "age": "young adult",
        "style": "angry",
        "target_count": 240,
        "en_prompts": [
            "An angry, stern adult man speaking firmly with intense frustration and strong emotion",
            "A furious, serious male voice speaking sharply with anger and high intensity",
        ],
        "filter": lambda m: m["pred_class"] == "male" and not m["is_whisper"] and m["utmos"] >= 2.5 and m["cer"] <= 0.18,
    },
    {
        "id": "angry_female",
        "gender": "female",
        "age": "young adult",
        "style": "angry",
        "target_count": 240,
        "en_prompts": [
            "An angry, frustrated adult woman speaking sharply with strong emotion and stern tone",
            "A furious, intense female voice expressing anger and irritation clearly",
        ],
        "filter": lambda m: m["pred_class"] == "female" and not m["is_whisper"] and m["utmos"] >= 2.5 and m["cer"] <= 0.18,
    },
    {
        "id": "sad_male",
        "gender": "male",
        "age": "young adult",
        "style": "sad",
        "target_count": 240,
        "en_prompts": [
            "A sad, melancholic adult man speaking softly and slowly with a heartbroken, emotional voice",
            "A sorrowful, gentle male voice filled with quiet grief and loneliness, speaking slowly",
        ],
        "filter": lambda m: m["pred_class"] == "male" and not m["is_whisper"] and m["utmos"] >= 2.6 and m["cer"] <= 0.18,
    },
    {
        "id": "sad_female",
        "gender": "female",
        "age": "young adult",
        "style": "sad",
        "target_count": 240,
        "en_prompts": [
            "A sad, melancholic adult woman speaking softly and slowly with a tearful, emotional voice",
            "A sorrowful, gentle female voice filled with quiet sadness and longing, speaking slowly",
        ],
        "filter": lambda m: m["pred_class"] == "female" and not m["is_whisper"] and m["utmos"] >= 2.6 and m["cer"] <= 0.18,
    },
    {
        "id": "excited_happy_male",
        "gender": "male",
        "age": "young adult",
        "style": "happy",
        "target_count": 240,
        "en_prompts": [
            "An excited, joyful, energetic young man speaking cheerfully with an enthusiastic upbeat voice",
            "A super happy, lively male host voice full of warmth, excitement and smiles",
        ],
        "filter": lambda m: m["pred_class"] == "male" and not m["is_whisper"] and m["utmos"] >= 2.6 and m["cer"] <= 0.18,
    },
    {
        "id": "excited_happy_female",
        "gender": "female",
        "age": "young adult",
        "style": "happy",
        "target_count": 240,
        "en_prompts": [
            "An excited, joyful, energetic young woman speaking cheerfully with a bright, happy voice",
            "A super happy, bubbly female voice full of warmth, laughter and enthusiasm",
        ],
        "filter": lambda m: m["pred_class"] == "female" and not m["is_whisper"] and m["utmos"] >= 2.6 and m["cer"] <= 0.18,
    },
    {
        "id": "anime_hs_girl",
        "gender": "female",
        "age": "teenager",
        "style": "anime",
        "target_count": 240,
        "en_prompts": [
            "A cute, bright, cheerful Japanese anime high school girl voice, high-pitched, sweet and expressive anime dubbing style",
            "A lively anime high school heroine voice, adorable high-pitched tone, clear expressive anime acting",
        ],
        "filter": lambda m: m["pred_class"] in ("female", "child") and m["f0_median_hz"] >= 245.0 and not m["is_whisper"] and m["cer"] <= 0.18,
    },
    {
        "id": "anime_ikemen_male",
        "gender": "male",
        "age": "young adult",
        "style": "anime",
        "target_count": 240,
        "en_prompts": [
            "A cool, smooth, deep-voiced anime male protagonist voice, calm, charismatic ikemen anime dubbing style",
            "A handsome young anime man with a rich, low, confident voice, composed and stylish Japanese anime acting",
        ],
        "filter": lambda m: m["pred_class"] == "male" and m["f0_median_hz"] <= 155.0 and not m["is_whisper"] and m["utmos"] >= 2.6 and m["cer"] <= 0.18,
    },
]


def main():
    parser = argparse.ArgumentParser(description="v8 Pillar C: 48 kHz Studio Style & Rare-Persona Self-Distillation")
    parser.add_argument("--out-dir", type=Path, default=Path("data/styles_distill"))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=8003)
    args = parser.parse_args()

    rng = random.Random(args.seed + args.shard_id * 1009)
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = args.out_dir / f"shard_{args.shard_id}.jsonl"

    text_pool = json.loads(TEXT_POOL_PATH.read_text(encoding="utf-8"))
    prose = text_pool["prose"]
    conv_m = text_pool["conv_male"] + text_pool["conv_neutral"]
    conv_f = text_pool["conv_female"] + text_pool["conv_neutral"]

    existing = {}
    if shard_jsonl.exists():
        for line in shard_jsonl.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                existing[r["archetype"]] = existing.get(r["archetype"], 0) + 1

    tts = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    sr = tts.tts_model.sample_rate
    evaluator = VoiceAutoEvaluator(device=args.device, load_utmos=True, load_whisper=True)

    t0 = time.time()
    total_saved = sum(existing.values())
    total_dur = 0.0

    with shard_jsonl.open("a", encoding="utf-8") as fout:
        for arch in PILLAR_C_ARCHETYPES:
            aid = arch["id"]
            target = max(1, int(round(arch["target_count"] / args.num_shards)))
            have = existing.get(aid, 0)
            if have >= target:
                continue

            conv_list = conv_m if arch["gender"] == "male" else conv_f
            use_prose_p = 0.75 if arch["style"] in ("news", "documentary") else 0.45
            attempts = 0
            max_attempts = target * 4
            logger.info(f"[Shard {args.shard_id}] Starting {aid}: need {target - have} (target={target})")

            while have < target and attempts < max_attempts:
                attempts += 1
                en_prompt = rng.choice(arch["en_prompts"])
                raw_text = rng.choice(prose) if rng.random() < use_prose_p else rng.choice(conv_list)
                utt_id = f"v8_dist_{aid}_s{args.shard_id}_{have:04d}"
                out_wav = wav_dir / f"{utt_id}.wav"

                try:
                    wav = tts.generate(
                        text=f"({en_prompt}){raw_text}",
                        cfg_value=rng.choice([2.0, 2.2]),
                        inference_timesteps=8,
                    )
                    dur = len(wav) / float(sr)
                    if dur < 3.0 or dur > 18.0:
                        continue
                    sf.write(str(out_wav), wav, sr)
                    m = evaluator.evaluate_wav(out_wav, ref_text=raw_text)
                    if arch["filter"](m):
                        rec = {
                            "utt_id": utt_id,
                            "audio": str(out_wav),
                            "raw_text": raw_text,
                            "description_th": "",
                            "description_en": en_prompt,
                            "paraphrases_th": [],
                            "paraphrases_en": arch["en_prompts"],
                            "archetype": aid,
                            "gender": arch["gender"],
                            "age": arch["age"],
                            "style": arch["style"],
                            "duration_sec": round(dur, 3),
                            "source": "v8_styles_distill",
                            "autoeval": {
                                "pred_class": m["pred_class"],
                                "p_female": m["p_female"],
                                "p_male": m["p_male"],
                                "p_child": m["p_child"],
                                "pred_age_years": m["pred_age_years"],
                                "f0_median_hz": m["f0_median_hz"],
                                "speaking_rate_cps": m["speaking_rate_cps"],
                                "speed_label": m["speed_label"],
                                "is_whisper": m["is_whisper"],
                                "utmos": m["utmos"],
                                "cer": m["cer"],
                            },
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        have += 1
                        total_saved += 1
                        total_dur += dur
                        if have % 25 == 0 or have == target:
                            logger.info(
                                f"[Shard {args.shard_id}] {aid}: {have}/{target} "
                                f"(pass={100*have/attempts:.0f}% | total={total_saved}, {total_dur/3600:.2f}h | {(time.time()-t0)/60:.1f}m)"
                            )
                    else:
                        out_wav.unlink(missing_ok=True)
                except Exception as e:
                    logger.warning(f"[Shard {args.shard_id}] {aid} error: {e}")
                    out_wav.unlink(missing_ok=True)

            logger.info(f"[Shard {args.shard_id}] Finished {aid}: {have}/{target} in {attempts} attempts")

    logger.info(f"[Shard {args.shard_id}] Pillar C COMPLETE! clips={total_saved}, hours={total_dur/3600:.2f}h in {(time.time()-t0)/60:.1f}m")
    os._exit(0)


if __name__ == "__main__":
    main()
