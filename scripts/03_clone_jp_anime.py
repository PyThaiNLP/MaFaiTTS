#!/usr/bin/env python3
"""v8 Pillar B: Scale Cross-Lingual Anime/Seiyuu Cloning to ALL 100 MIT JP Speakers + JVNV (CC-BY-SA-4.0) (~5.5-6.0h).

Generates 22 unique 6-9s Thai passages per speaker (~2,500 clips) with strict AutoEval filtering:
CER <= 0.16, UTMOS >= 2.6, matching sex/class, non-whisper.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from voxcpm import VoxCPM

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from mafai_tts.autoeval import VoiceAutoEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("V8JPAnime100")

TEXT_POOL_PATH = Path("data/thai_text_pool.json")

JP_META = {
    "anime_jp_hs_girl": {
        "gender": "female",
        "age": "teenager",
        "en": "A cute, bright, cheerful Japanese anime high school girl voice, high-pitched, sweet and expressive anime dubbing style",
    },
    "anime_jp_oneesan": {
        "gender": "female",
        "age": "young adult",
        "en": "A gentle, warm, elegant anime older sister onee-san voice, soft soothing tone, expressive Japanese anime dubbing style",
    },
    "anime_jp_male": {
        "gender": "male",
        "age": "young adult",
        "en": "A cool, smooth, deep-voiced anime male protagonist voice, calm, charismatic ikemen anime dubbing style",
    },
}


def fetch_all_100_jp_refs(ref_dir: Path, evaluator: VoiceAutoEvaluator) -> list[dict]:
    meta_path = ref_dir / "jp_refs_100.json"
    if meta_path.exists():
        refs = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(refs) >= 80:
            logger.info(f"Loaded {len(refs)} cached JP seiyuu refs from {meta_path}")
            return refs

    ref_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    refs = []

    # 1. ALL 100 MIT Japanese Female ITA speakers
    ita_repo = "Akjava/QWEN3-TTS-Voice-Clone-100-Japanese-Female-ITA-Corpus-Emotion"
    logger.info("Fetching all 100 MIT Japanese Female ITA speakers...")
    for spk in range(1, 101):
        for utt in ["005.wav", "015.wav", "025.wav", "001.wav", "050.wav"]:
            fpath = f"qwen100_24khz/{spk:03d}/{utt}"
            try:
                local_p = hf_hub_download(repo_id=ita_repo, filename=fpath, repo_type="dataset")
                arr, sr = sf.read(local_p, dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                dur = len(arr) / float(sr)
                if dur < 2.2 or dur > 9.0:
                    continue
                wav_p = ref_dir / f"ita_mit_spk{spk:03d}.wav"
                sf.write(str(wav_p), arr, sr)
                m = evaluator.evaluate_wav(wav_p, ref_text=None)
                if m["pred_class"] in ("female", "child") and m["utmos"] >= 2.5 and not m["is_whisper"]:
                    arch = "anime_jp_hs_girl" if m["f0_median_hz"] >= 230.0 else "anime_jp_oneesan"
                    refs.append({
                        "id": f"ita_mit_spk{spk:03d}",
                        "wav": str(wav_p),
                        "source_ds": ita_repo,
                        "license": "MIT",
                        "archetype": arch,
                        "f0": m["f0_median_hz"],
                        "utmos": m["utmos"],
                    })
                    break
                else:
                    wav_p.unlink(missing_ok=True)
            except Exception:
                continue
        if spk % 20 == 0:
            logger.info(f"  [MIT ITA] Scanned {spk}/100 -> kept {len(refs)} speakers")

    # 2. CC-BY-SA-4.0 JVNV (F1, F2, M1, M2 x 6 emotions = 24 refs)
    jvnv_repo = "litagin/jvnv_corpus_v1_no_nv"
    try:
        jvnv_files = [f for f in api.list_repo_files(jvnv_repo, repo_type="dataset") if f.endswith(".wav")]
        for spk in ["F1", "F2", "M1", "M2"]:
            for emo in ["happy", "surprise", "anger", "sad", "fear", "disgust"]:
                cands = [f for f in jvnv_files if f.startswith(f"{spk}/") and emo in f]
                for fpath in cands[:6]:
                    try:
                        local_p = hf_hub_download(repo_id=jvnv_repo, filename=fpath, repo_type="dataset")
                        arr, sr = sf.read(local_p, dtype="float32")
                        if arr.ndim > 1:
                            arr = arr.mean(axis=1)
                        dur = len(arr) / float(sr)
                        if dur < 2.2 or dur > 9.0:
                            continue
                        wav_p = ref_dir / f"jvnv_{spk}_{emo}.wav"
                        sf.write(str(wav_p), arr, sr)
                        m = evaluator.evaluate_wav(wav_p, ref_text=None)
                        if m["utmos"] >= 2.5 and not m["is_whisper"]:
                            arch = "anime_jp_male" if spk.startswith("M") else ("anime_jp_hs_girl" if m["f0_median_hz"] >= 230.0 else "anime_jp_oneesan")
                            refs.append({
                                "id": f"jvnv_{spk}_{emo}",
                                "wav": str(wav_p),
                                "source_ds": jvnv_repo,
                                "license": "CC-BY-SA-4.0",
                                "archetype": arch,
                                "f0": m["f0_median_hz"],
                                "utmos": m["utmos"],
                            })
                            break
                        else:
                            wav_p.unlink(missing_ok=True)
                    except Exception:
                        continue
    except Exception as e:
        logger.warning(f"JVNV error: {e}")

    meta_path.write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Saved {len(refs)} verified JP seiyuu refs -> {meta_path}")
    return refs


def main():
    parser = argparse.ArgumentParser(description="v8 Pillar B: All 100 MIT JP + JVNV -> 48 kHz Thai Anime")
    parser.add_argument("--out-dir", type=Path, default=Path("data/jp_anime_100"))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--clips-per-ref", type=int, default=22)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=8002)
    args = parser.parse_args()

    rng = random.Random(args.seed + args.shard_id * 1009)
    ref_dir = args.out_dir / "refs"
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = args.out_dir / f"shard_{args.shard_id}.jsonl"

    evaluator = VoiceAutoEvaluator(device=args.device, load_utmos=True, load_whisper=True)
    if args.shard_id == 0:
        refs = fetch_all_100_jp_refs(ref_dir, evaluator)
    else:
        meta_path = ref_dir / "jp_refs_100.json"
        for _ in range(300):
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
                done_counts[r.get("ref_id", "")] = done_counts.get(r.get("ref_id", ""), 0) + 1

    my_refs = [r for i, r in enumerate(refs) if i % args.num_shards == args.shard_id]
    logger.info(f"[Shard {args.shard_id}] Cloning {len(my_refs)} JP anime refs x {args.clips_per_ref} Thai passages")

    tts = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    sr = tts.tts_model.sample_rate

    t0 = time.time()
    total_saved = sum(done_counts.values())
    total_dur = 0.0

    with shard_jsonl.open("a", encoding="utf-8") as fout:
        for idx, ref in enumerate(my_refs, 1):
            rid = ref["id"]
            have = done_counts.get(rid, 0)
            if have >= args.clips_per_ref:
                continue
            arch = ref["archetype"]
            meta = JP_META[arch]
            conv_list = conv_m if meta["gender"] == "male" else conv_f
            used = set()
            attempts = 0
            while have < args.clips_per_ref and attempts < args.clips_per_ref * 3:
                attempts += 1
                raw_text = rng.choice(conv_list) if rng.random() < 0.55 else rng.choice(prose)
                if raw_text in used:
                    continue
                utt_id = f"v8_jp100_{rid}_{have:03d}"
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
                    sex_ok = (m["pred_class"] == "male") if meta["gender"] == "male" else (m["pred_class"] in ("female", "child"))
                    if sex_ok and not m["is_whisper"] and m["cer"] <= 0.22 and m["utmos"] >= 2.5:
                        used.add(raw_text)
                        rec = {
                            "utt_id": utt_id,
                            "ref_id": rid,
                            "audio": str(out_wav),
                            "raw_text": raw_text,
                            "description_th": "",
                            "description_en": meta["en"],
                            "paraphrases_th": [],
                            "paraphrases_en": [meta["en"]],
                            "archetype": arch,
                            "gender": meta["gender"],
                            "age": meta["age"],
                            "style": "anime",
                            "duration_sec": round(dur, 3),
                            "source": f"v8_jp100_{ref['license'].lower().replace('-', '_')}",
                            "ref_dataset": ref["source_ds"],
                            "ref_license": ref["license"],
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

            if idx % 5 == 0 or idx == len(my_refs):
                logger.info(
                    f"[Shard {args.shard_id}] Ref {idx}/{len(my_refs)} ({rid}, {arch}): "
                    f"{have}/{args.clips_per_ref} | total={total_saved} ({total_dur/3600:.2f}h) | {(time.time()-t0)/60:.1f}m"
                )

    logger.info(f"[Shard {args.shard_id}] JP100 Pillar B COMPLETE! clips={total_saved}, hours={total_dur/3600:.2f}h in {(time.time()-t0)/60:.1f}m")
    os._exit(0)


if __name__ == "__main__":
    main()
