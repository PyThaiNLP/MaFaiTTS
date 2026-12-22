#!/usr/bin/env python3
"""Package data_v8_30h (29.91h, 14,685 studio-only 48 kHz clips) as a Hugging Face Hub-ready Parquet dataset.

Output directory: `hf_release/dataset`
  - `data/train-00000-of-NNNNN.parquet` (lossless 48 kHz FLAC audio bytes embedded)
  - `data/validation-00000-of-00001.parquet`
  - `README.md` (with Hugging Face Hub YAML frontmatter, schema, license attribution & usage)
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Features, Sequence, Value, load_dataset

SRC_DIR = Path("data")
OUT_DIR = Path("hf_release/dataset")
DATA_DIR = OUT_DIR / "data"


def wav_to_flac_bytes(wav_path: str) -> bytes:
    arr, sr = sf.read(wav_path, dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def row_to_hf_record(r: dict) -> dict:
    ae = r.get("autoeval") or {}
    utt_id = r["utt_id"]
    flac_bytes = wav_to_flac_bytes(r["audio"])
    return {
        "utt_id": str(utt_id),
        "audio": {"bytes": flac_bytes, "path": f"{utt_id}.flac"},
        "text": str(r["raw_text"]),
        "description_th": str(r.get("description_th") or ""),
        "description_en": str(r.get("description_en") or ""),
        "paraphrases_th": [str(x) for x in (r.get("paraphrases_th") or [])],
        "paraphrases_en": [str(x) for x in (r.get("paraphrases_en") or [])],
        "gender": str(r.get("gender") or ""),
        "age": str(r.get("age") or ""),
        "style": str(r.get("style") or ""),
        "archetype": str(r.get("archetype") or ""),
        "duration_sec": float(r.get("duration_sec") or 0.0),
        "source": str(r.get("source") or ""),
        "ref_dataset": str(r.get("ref_dataset") or ""),
        "ref_license": str(r.get("ref_license") or "Apache-2.0"),
        "pred_class": str(ae.get("pred_class") or ""),
        "pred_age_years": float(ae.get("pred_age_years") or 0.0),
        "f0_median_hz": float(ae.get("f0_median_hz") or 0.0),
        "speaking_rate_cps": float(ae.get("speaking_rate_cps") or 0.0),
        "is_whisper": bool(ae.get("is_whisper", False)),
        "utmos": float(ae.get("utmos") or 0.0),
        "cer": float(ae.get("cer") or 0.0),
    }


ARROW_SCHEMA = pa.schema([
    ("utt_id", pa.string()),
    ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ("text", pa.string()),
    ("description_th", pa.string()),
    ("description_en", pa.string()),
    ("paraphrases_th", pa.list_(pa.string())),
    ("paraphrases_en", pa.list_(pa.string())),
    ("gender", pa.string()),
    ("age", pa.string()),
    ("style", pa.string()),
    ("archetype", pa.string()),
    ("duration_sec", pa.float32()),
    ("source", pa.string()),
    ("ref_dataset", pa.string()),
    ("ref_license", pa.string()),
    ("pred_class", pa.string()),
    ("pred_age_years", pa.float32()),
    ("f0_median_hz", pa.float32()),
    ("speaking_rate_cps", pa.float32()),
    ("is_whisper", pa.bool_()),
    ("utmos", pa.float32()),
    ("cer", pa.float32()),
])

HF_FEATURES = Features({
    "utt_id": Value("string"),
    "audio": Audio(sampling_rate=48000),
    "text": Value("string"),
    "description_th": Value("string"),
    "description_en": Value("string"),
    "paraphrases_th": Sequence(Value("string")),
    "paraphrases_en": Sequence(Value("string")),
    "gender": Value("string"),
    "age": Value("string"),
    "style": Value("string"),
    "archetype": Value("string"),
    "duration_sec": Value("float32"),
    "source": Value("string"),
    "ref_dataset": Value("string"),
    "ref_license": Value("string"),
    "pred_class": Value("string"),
    "pred_age_years": Value("float32"),
    "f0_median_hz": Value("float32"),
    "speaking_rate_cps": Value("float32"),
    "is_whisper": Value("bool"),
    "utmos": Value("float32"),
    "cer": Value("float32"),
})


def write_split_parquet(jsonl_path: Path, split_name: str, rows_per_shard: int = 1200) -> tuple[int, int]:
    raw_rows = [json.loads(l) for l in jsonl_path.open("r", encoding="utf-8") if l.strip()]
    num_shards = max(1, math.ceil(len(raw_rows) / rows_per_shard))
    total_bytes = 0

    # Embed HuggingFace `datasets` feature metadata into Parquet schema so load_dataset decodes Audio automatically!
    hf_meta = {"info": {"features": HF_FEATURES.to_dict()}}
    schema_with_meta = ARROW_SCHEMA.with_metadata({b"huggingface": json.dumps(hf_meta).encode("utf-8")})

    for shard_idx in range(num_shards):
        chunk = raw_rows[shard_idx * rows_per_shard : (shard_idx + 1) * rows_per_shard]
        records = [row_to_hf_record(r) for r in chunk]
        table = pa.Table.from_pylist(records, schema=schema_with_meta)
        out_path = DATA_DIR / f"{split_name}-{shard_idx:05d}-of-{num_shards:05d}.parquet"
        pq.write_table(table, str(out_path), compression="snappy")
        sz = out_path.stat().st_size
        total_bytes += sz
        print(f"  Wrote {out_path.name} ({len(records):,} rows, {sz/1e6:.1f} MB)", flush=True)

    return len(raw_rows), total_bytes


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for old in DATA_DIR.glob("*.parquet"):
        old.unlink()

    print("Packaging validation split...")
    n_val, b_val = write_split_parquet(SRC_DIR / "val.jsonl", "validation", rows_per_shard=1000)

    print("Packaging train split...")
    n_train, b_train = write_split_parquet(SRC_DIR / "train.jsonl", "train", rows_per_shard=1200)

    stats = json.loads((SRC_DIR / "stats.json").read_text(encoding="utf-8"))
    card_body = (SRC_DIR / "DATASET_CARD.md").read_text(encoding="utf-8")

    readme = f"""---
license: cc-by-sa-4.0
language:
- th
- en
task_categories:
- text-to-speech
pretty_name: MaFaiTTS v1 Dataset (30h Studio-Only, 48 kHz)
size_categories:
- 10K<n<100K
tags:
- thai
- tts
- voice-design
- audio
- 48khz
- anime
- studio
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: validation
    path: data/validation-*.parquet
---

{card_body}

## Usage with Hugging Face `datasets`

```python
from datasets import load_dataset

ds = load_dataset("pythainlp/MaFaiTTS-v1-dataset")
sample = ds["train"][0]
print(sample["description_th"])
print(sample["text"])
print(sample["audio"]["sampling_rate"], len(sample["audio"]["array"]))
```

## License & Attribution
This dataset is released under **CC-BY-SA-4.0** (compatible with all constituent open-licensed sources):
- `openbmb/VoxCPM2` (**Apache-2.0**)
- `mythicinfinity/libritts_r` (**CC-BY-4.0**)
- `Akjava/QWEN3-TTS-Voice-Clone-100-Japanese-Female-ITA-Corpus-Emotion` (**MIT**)
- `litagin/jvnv_corpus_v1_no_nv` (**CC-BY-SA-4.0**)
- `wikimedia/wikipedia` Thai prose (**CC-BY-SA-4.0**)
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"HF Parquet Dataset Ready -> {OUT_DIR}")
    print(f"  train     : {n_train:,} rows ({b_train/1e9:.2f} GB)")
    print(f"  validation: {n_val:,} rows ({b_val/1e9:.2f} GB)")
    print(f"  total size: {(b_train+b_val)/1e9:.2f} GB (lossless 48 kHz FLAC in Parquet)")
    print("=" * 72)

    # Verify loading directly with Hugging Face `datasets`!
    print("Verifying with datasets.load_dataset(...)...")
    ds = load_dataset(str(OUT_DIR))
    print(ds)
    ex = ds["validation"][0]
    print(
        f"Sample check OK: utt_id={ex['utt_id']} | sr={ex['audio']['sampling_rate']} Hz | "
        f"samples={len(ex['audio']['array'])} | desc_th={ex['description_th'][:50]} | utmos={ex['utmos']:.2f}"
    )


if __name__ == "__main__":
    main()
