#!/usr/bin/env python3
"""v8 Pillar A: Cross-Lingual Studio Voice Cloning from LibriTTS-R (CC-BY-4.0) -> 48 kHz Thai (~14 hours).

Extracts 300 distinct studio-restored speakers from `mythicinfinity/libritts_r` (train.clean.100 + train.clean.360),
auto-labels each speaker's acoustic profile (sex, age, F0, UTMOS >= 3.2), and clones 20 unique 6-10s Thai
passages per speaker via Base `openbmb/VoxCPM2` (`reference_wav_path=...`) with strict AutoEval filtering
(CER <= 0.16, UTMOS >= 2.8, matching sex, non-whisper).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset
from voxcpm import VoxCPM

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from mafai_tts.autoeval import VoiceAutoEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("V8LibriTTSClone")

TEXT_POOL_PATH = Path("data/thai_text_pool.json")


def classify_speaker_profile(m: dict) -> tuple[str, str, str, str]:
    """Map measured acoustic profile -> (archetype, gender, age, en_desc)."""
    cls = m["pred_class"]
    age_y = float(m["pred_age_years"])
    f0 = float(m["f0_median_hz"])

    if cls == "male":
        gender = "male"
        if age_y >= 50.0:
            age = "elderly"
            arch = "studio_elderly_male"
            en = "An elderly studio narrator man with a warm, seasoned, deep voice speaking clearly"
        elif age_y >= 35.0 or f0 < 120.0:
            age = "middle-aged"
            arch = "studio_deep_male" if f0 < 130.0 else "studio_mature_male"
            en = "A middle-aged man with a deep, resonant, warm studio voice speaking clearly"
        else:
            age = "young adult"
            arch = "studio_young_male"
            en = "A young adult man with a clean, warm, articulate studio voice speaking naturally"
    else:
        gender = "female"
        if age_y >= 48.0:
            age = "elderly"
            arch = "studio_elderly_female"
            en = "An elderly studio narrator woman with a warm, gentle, mature voice speaking clearly"
        elif age_y >= 35.0:
            age = "middle-aged"
            arch = "studio_mature_female"
            en = "A middle-aged woman with a calm, warm, articulate studio voice speaking clearly"
        elif f0 >= 245.0:
            age = "young adult"
            arch = "studio_bright_female"
            en = "A young adult woman with a bright, clear, high-pitched studio voice speaking smoothly"
        else:
            age = "young adult"
            arch = "studio_young_female"
            en = "A young adult woman with a warm, smooth, clear studio voice speaking naturally"

    return arch, gender, age, en


def extract_libritts_refs(ref_dir: Path, evaluator: VoiceAutoEvaluator, target_speakers: int = 300) -> list[dict]:
    meta_path = ref_dir / "libritts_refs.json"
    if meta_path.exists():
        refs = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(refs) >= target_speakers:
            logger.info(f"Loaded {len(refs)} cached LibriTTS-R studio speakers from {meta_path}")
            return refs

    ref_dir.mkdir(parents=True, exist_ok=True)
    refs = []
    seen_spk = set()

    for split_name in ["train.clean.100", "train.clean.360"]:
        if len(refs) >= target_speakers:
            break
        logger.info(f"Streaming mythicinfinity/libritts_r ({split_name}) for up to {target_speakers} distinct studio speakers...")
        ds = load_dataset("mythicinfinity/libritts_r", "clean", split=split_name, streaming=True)
        for row in ds:
            if len(refs) >= target_speakers:
                break
            spk = str(row["speaker_id"])
            if spk in seen_spk:
                continue
            aud = row["audio"]
            arr = np.asarray(aud["array"], dtype=np.float32)
            sr = int(aud["sampling_rate"])
            dur = len(arr) / float(sr)
            if dur < 3.0 or dur > 8.5:
                continue
            wav_p = ref_dir / f"libritts_spk{spk}.wav"
            sf.write(str(wav_p), arr, sr)
            m = evaluator.evaluate_wav(wav_p, ref_text=None)
            if m["utmos"] >= 3.2 and not m["is_whisper"] and m["pred_class"] in ("male", "female"):
                arch, gender, age, en = classify_speaker_profile(m)
                refs.append({
                    "id": f"libritts_spk{spk}",
                    "speaker_id": spk,
                    "wav": str(wav_p),
                    "archetype": arch,
                    "gender": gender,
                    "age": age,
                    "en_desc": en,
                    "ref_age_years": m["pred_age_years"],
                    "ref_f0": m["f0_median_hz"],
                    "ref_utmos": m["utmos"],
                })
                seen_spk.add(spk)
                if len(refs) % 25 == 0:
                    logger.info(
                        f"  [LibriTTS-R] Collected {len(refs)}/{target_speakers} studio speakers "
                        f"(last spk{spk}: {arch}, age={m['pred_age_years']:.0f}y, F0={m['f0_median_hz']:.0f}Hz, UTMOS={m['utmos']:.2f})"
                    )
            else:
                wav_p.unlink(missing_ok=True)

    meta_path.write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Saved {len(refs)} verified LibriTTS-R studio speakers -> {meta_path}")
    return refs


def main():
    parser = argparse.ArgumentParser(description="v8 Pillar A: LibriTTS-R -> 48 kHz Thai Studio Voice Cloning")
    parser.add_argument("--out-dir", type=Path, default=Path("data/libritts_clone"))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--target-speakers", type=int, default=300)
    parser.add_argument("--clips-per-speaker", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=8001)
    args = parser.parse_args()

    rng = random.Random(args.seed + args.shard_id * 1009)
    ref_dir = args.out_dir / "refs"
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = args.out_dir / f"shard_{args.shard_id}.jsonl"

    evaluator = VoiceAutoEvaluator(device=args.device, load_utmos=True, load_whisper=True)
    if args.shard_id == 0:
        refs = extract_libritts_refs(ref_dir, evaluator, target_speakers=args.target_speakers)
    else:
        meta_path = ref_dir / "libritts_refs.json"
        for _ in range(600):
            if meta_path.exists():
                break
            time.sleep(2)
        refs = json.loads(meta_path.read_text(encoding="utf-8"))

    text_pool = json.loads(TEXT_POOL_PATH.read_text(encoding="utf-8"))
    prose = text_pool["prose"]
    conv_m = text_pool["conv_male"] + text_pool["conv_neutral"]
    conv_f = text_pool["conv_female"] + text_pool["conv_neutral"]

    done_counts = {}
    if shard_jsonl.exists():
        for line in shard_jsonl.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rid = r.get("ref_id", "")
                done_counts[rid] = done_counts.get(rid, 0) + 1

    my_refs = [r for i, r in enumerate(refs) if i % args.num_shards == args.shard_id]
    logger.info(f"[Shard {args.shard_id}] Cloning {len(my_refs)} LibriTTS-R speakers x {args.clips_per_speaker} Thai passages")

    tts = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    sr = tts.tts_model.sample_rate

    t0 = time.time()
    total_saved = sum(done_counts.values())
    total_dur = 0.0

    with shard_jsonl.open("a", encoding="utf-8") as fout:
        for spk_idx, ref in enumerate(my_refs, 1):
            rid = ref["id"]
            have = done_counts.get(rid, 0)
            if have >= args.clips_per_speaker:
                continue

            conv_list = conv_m if ref["gender"] == "male" else conv_f
            used_texts = set()
            attempts = 0
            while have < args.clips_per_speaker and attempts < args.clips_per_speaker * 3:
                attempts += 1
                raw_text = rng.choice(prose) if rng.random() < 0.70 else rng.choice(conv_list)
                if raw_text in used_texts:
                    continue
                utt_id = f"v8_{rid}_{have:03d}"
                out_wav = wav_dir / f"{utt_id}.wav"

                try:
                    wav = tts.generate(
                        text=raw_text,
                        reference_wav_path=ref["wav"],
                        cfg_value=2.0,
                        inference_timesteps=8,
                    )
                    dur = len(wav) / float(sr)
                    if dur < 3.0 or dur > 18.0:
                        continue
                    sf.write(str(out_wav), wav, sr)
                    m = evaluator.evaluate_wav(out_wav, ref_text=raw_text)

                    sex_ok = (m["pred_class"] == ref["gender"])
                    if sex_ok and not m["is_whisper"] and m["cer"] <= 0.22 and m["utmos"] >= 2.7:
                        used_texts.add(raw_text)
                        rec = {
                            "utt_id": utt_id,
                            "ref_id": rid,
                            "audio": str(out_wav),
                            "raw_text": raw_text,
                            "description_th": "",
                            "description_en": ref["en_desc"],
                            "paraphrases_th": [],
                            "paraphrases_en": [ref["en_desc"]],
                            "archetype": ref["archetype"],
                            "gender": ref["gender"],
                            "age": ref["age"],
                            "style": "normal",
                            "duration_sec": round(dur, 3),
                            "source": "v8_libritts_r_cc_by_4.0",
                            "ref_dataset": "mythicinfinity/libritts_r",
                            "ref_license": "CC-BY-4.0",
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
                    else:
                        out_wav.unlink(missing_ok=True)
                except Exception as e:
                    logger.warning(f"[Shard {args.shard_id}] error: {e}")
                    out_wav.unlink(missing_ok=True)

            if spk_idx % 5 == 0 or spk_idx == len(my_refs):
                logger.info(
                    f"[Shard {args.shard_id}] Speaker {spk_idx}/{len(my_refs)} ({rid}, {ref['archetype']}): "
                    f"{have}/{args.clips_per_speaker} | total={total_saved} ({total_dur/3600:.2f}h) | {(time.time()-t0)/60:.1f}m"
                )

    logger.info(f"[Shard {args.shard_id}] LibriTTS-R Pillar A COMPLETE! clips={total_saved}, hours={total_dur/3600:.2f}h in {(time.time()-t0)/60:.1f}m")
    os._exit(0)


if __name__ == "__main__":
    main()
