#!/usr/bin/env python3
"""Step 5B (Shortcut): Download ready-to-train MaFaiTTS-v1-dataset from Hugging Face Hub.

Extracts 48 kHz WAVs and writes `data/train.jsonl` + `data/val.jsonl` so you can skip
Steps 1-5 and immediately run Step 7 (`scripts/run_train.sh`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
from datasets import load_dataset


def export_split(ds_split, out_jsonl: Path, wav_dir: Path) -> int:
    wav_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for row in ds_split:
            utt_id = row["utt_id"]
            wav_path = wav_dir / f"{utt_id}.wav"
            if not wav_path.exists():
                aud = row["audio"]
                sf.write(str(wav_path), aud["array"], int(aud["sampling_rate"]))
            rec = {
                "utt_id": utt_id,
                "audio": str(wav_path.resolve()),
                "raw_text": row["text"],
                "description_th": row["description_th"],
                "description_en": row["description_en"],
                "paraphrases_th": row["paraphrases_th"],
                "paraphrases_en": row["paraphrases_en"],
                "gender": row["gender"],
                "age": row["age"],
                "style": row["style"],
                "archetype": row["archetype"],
                "duration_sec": float(row["duration_sec"]),
                "source": row["source"],
                "ref_dataset": row.get("ref_dataset", ""),
                "ref_license": row.get("ref_license", ""),
                "autoeval": {
                    "pred_class": row["pred_class"],
                    "pred_age_years": float(row["pred_age_years"]),
                    "f0_median_hz": float(row["f0_median_hz"]),
                    "speaking_rate_cps": float(row["speaking_rate_cps"]),
                    "is_whisper": bool(row["is_whisper"]),
                    "utmos": float(row["utmos"]),
                    "cer": float(row["cer"]),
                },
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if count % 2000 == 0:
                print(f"  Exported {count:,} rows -> {out_jsonl.name}", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description="Download pythainlp/MaFaiTTS-v1-dataset into local data/")
    parser.add_argument("--repo-id", type=str, default="pythainlp/MaFaiTTS-v1-dataset")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wavs"

    print(f"Loading {args.repo_id} from Hugging Face Hub...")
    ds = load_dataset(args.repo_id)

    n_train = export_split(ds["train"], args.out_dir / "train.jsonl", wav_dir)
    n_val = export_split(ds["validation"], args.out_dir / "val.jsonl", wav_dir)
    print(f"Done! Exported train={n_train:,} and val={n_val:,} into {args.out_dir}")


if __name__ == "__main__":
    main()
