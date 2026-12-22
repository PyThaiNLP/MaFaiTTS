#!/usr/bin/env python3
"""Master v8 30-Hour Studio-Only (ZERO ASR) Thai Voice-Design Dataset Assembler.

Strictly excludes ALL ASR datasets (`gowajee`, `fleurs_th`, `thai_ser`, `real_elderly_th`, Common Voice).
Combines 100% 48 kHz studio-clean, AutoEval-verified Thai speech:
  - Existing v7 studio-only clips (~3.78h)
  - Pillar A: LibriTTS-R (CC-BY-4.0) 300+ studio speakers cloned -> Thai (~14h)
  - Pillar B: All 100 MIT JP ITA + JVNV (CC-BY-SA-4.0) anime/seiyuu cloned -> Thai (~5.5h)
  - Pillar C: Pure VoxCPM2 48 kHz style/age/emotion self-distillation (~7h)
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from mafai_tts.prompts import build_compositional_prompts

ROOT = Path(".")
OUT_DIR = ROOT / "data_v8_30h"
ASR_SOURCES = {"gowajee", "fleurs_th", "thai_ser", "real_elderly_th", "common_voice"}


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def main():
    rng = random.Random(2028)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    seen_audio = set()

    def ingest(paths: list[Path], label: str):
        n = 0
        dur = 0.0
        for p in paths:
            for r in load_jsonl(p):
                if r.get("source", "") in ASR_SOURCES:
                    continue
                aud = r.get("audio", "")
                if not aud or aud in seen_audio or not Path(aud).exists():
                    continue
                if "autoeval" not in r:
                    continue
                seen_audio.add(aud)
                all_rows.append(r)
                n += 1
                dur += float(r.get("duration_sec") or 0.0)
        print(f"  Ingested {label:28s}: {n:6,d} clips | {dur/3600:5.2f} h")

    ingest([ROOT / "data_v7/train.jsonl", ROOT / "data_v7/val.jsonl"], "v7 studio-only (zero ASR)")
    ingest(sorted((OUT_DIR / "libritts_clone").glob("shard_*.jsonl")), "Pillar A: LibriTTS-R (CC-BY)")
    ingest(sorted((OUT_DIR / "jp_anime_100").glob("shard_*.jsonl")), "Pillar B: 100 MIT JP + JVNV")
    ingest(sorted((OUT_DIR / "styles_distill").glob("shard_*.jsonl")), "Pillar C: Styles/Emotions")

    print(f"\nExpanding acoustic-grounded Thai & English prompts for {len(all_rows):,} clips...")
    for r in all_rows:
        th_p, en_p = build_compositional_prompts(r, rng)
        r["paraphrases_th"] = th_p
        r["paraphrases_en"] = en_p
        r["description_th"] = rng.choice(th_p)
        r["description_en"] = rng.choice(en_p)

    # Stratified split (97% train / 3% val, capped at 25 val per archetype)
    by_arch = defaultdict(list)
    for r in all_rows:
        by_arch[r["archetype"]].append(r)

    train_rows, val_rows = [], []
    arch_stats = {}
    for arch, items in sorted(by_arch.items()):
        rng.shuffle(items)
        n_val = 0 if len(items) <= 2 else max(1, min(25, len(items) - 1, int(len(items) * 0.03)))
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])
        tot_h = sum(float(x.get("duration_sec") or 0.0) for x in items) / 3600.0
        ut = sum(x["autoeval"]["utmos"] for x in items) / len(items)
        cr = sum(x["autoeval"]["cer"] for x in items) / len(items)
        f0 = sum(x["autoeval"]["f0_median_hz"] for x in items) / len(items)
        arch_stats[arch] = {
            "total": len(items),
            "train": len(items) - n_val,
            "val": n_val,
            "hours": round(tot_h, 2),
            "uniq_th": len(set(x["description_th"] for x in items)),
            "uniq_txt": len(set(x["raw_text"] for x in items)),
            "mean_utmos": round(ut, 2),
            "mean_cer": round(cr, 3),
            "mean_f0": round(f0, 1),
        }

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_DIR / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_hours = sum(float(r.get("duration_sec") or 0.0) for r in all_rows) / 3600.0
    stats = {
        "total_clips": len(all_rows),
        "train_clips": len(train_rows),
        "val_clips": len(val_rows),
        "total_hours": round(total_hours, 2),
        "unique_raw_text": len(set(r["raw_text"] for r in all_rows)),
        "unique_description_th": len(set(r["description_th"] for r in all_rows)),
        "unique_paraphrases_th": len(set(p for r in all_rows for p in r["paraphrases_th"])),
        "mean_utmos": round(sum(r["autoeval"]["utmos"] for r in all_rows) / max(len(all_rows), 1), 3),
        "mean_cer": round(sum(r["autoeval"]["cer"] for r in all_rows) / max(len(all_rows), 1), 4),
        "by_gender": dict(Counter(r["gender"] for r in all_rows)),
        "by_age": dict(Counter(r["age"] for r in all_rows)),
        "by_style": dict(Counter(r["style"] for r in all_rows)),
        "by_source": dict(Counter(r["source"] for r in all_rows)),
        "by_archetype": arch_stats,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# MaFaiTTS v1 Dataset (30h Studio-Only, Zero-ASR, 48 kHz, AutoEval-Verified)",
        "",
        f"- **Total Duration:** `{stats['total_hours']:.2f}` hours (`{stats['total_clips']:,}` unique 48 kHz clips: `{stats['train_clips']:,}` train / `{stats['val_clips']:,}` val)",
        f"- **Zero ASR Data:** 100% studio-clean 48 kHz audio (zero Common Voice, zero ASR corpora)",
        f"- **Unique Thai Passages:** `{stats['unique_raw_text']:,}`",
        f"- **Unique Thai Prompts:** `{stats['unique_description_th']:,}` active / `{stats['unique_paraphrases_th']:,}` total paraphrases",
        f"- **100% Uniform AutoEval Coverage:** Mean `UTMOS = {stats['mean_utmos']:.2f}`, Mean `CER = {stats['mean_cer']:.3f}`",
        "",
        "## Coverage & Open Licenses",
        f"- **Gender:** `{stats['by_gender']}`",
        f"- **Age:** `{stats['by_age']}`",
        f"- **Style:** `{stats['by_style']}`",
        f"- **Source:** `{stats['by_source']}`",
        "",
        "## Per-Archetype Quality Audit",
        "| Archetype | Clips | Hours | Uniq Prompts | Uniq Texts | UTMOS | CER | Mean F0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch, st in arch_stats.items():
        md.append(
            f"| `{arch}` | {st['total']} | {st['hours']:.2f}h | {st['uniq_th']} | {st['uniq_txt']} | {st['mean_utmos']:.2f} | {st['mean_cer']:.3f} | {st['mean_f0']:.1f} Hz |"
        )
    (OUT_DIR / "DATASET_CARD.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("=" * 72)
    print(f"V8 30H STUDIO-ONLY DATASET READY -> {OUT_DIR}")
    print(f"  Total: {stats['total_clips']:,} clips ({stats['train_clips']:,} train / {stats['val_clips']:,} val) | {stats['total_hours']:.2f} hours")
    print(f"  Unique Thai passages: {stats['unique_raw_text']:,} | Unique Thai prompts: {stats['unique_description_th']:,}")
    print(f"  Mean UTMOS: {stats['mean_utmos']:.2f} | Mean CER: {stats['mean_cer']:.3f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
