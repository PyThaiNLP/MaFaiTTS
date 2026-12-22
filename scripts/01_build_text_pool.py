#!/usr/bin/env python3
"""Build a 20,000+ unique, clean Thai multi-sentence passage pool (75-175 chars -> 6-10s/clip) for v8 30h dataset."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from datasets import load_dataset

OUT_PATH = Path("data/thai_text_pool.json")
THAI_CLEAN_RE = re.compile(r"^[\u0E00-\u0E5B\s]+$")
BAD_SUBSTRINGS = ["วิกิพีเดีย", "หมวดหมู่", "อ้างอิง", "แหล่งข้อมูลอื่น", "ดูเพิ่ม", "แก้ไข", "ค.ศ.", "พ.ศ.", "http", "www"]


def is_clean_thai_passage(s: str) -> bool:
    s = " ".join(s.split())
    if len(s) < 70 or len(s) > 175:
        return False
    # Reject digits (both Arabic and Thai digits), Latin letters, brackets, punctuation clutter
    if re.search(r"[0-9A-Za-z\(\)\[\]\{\}\"\'\/\\:;=+*#@%&<>|_~–—•…]", s):
        return False
    if re.search(r"[\u0E50-\u0E59]", s):
        return False
    if not THAI_CLEAN_RE.match(s):
        return False
    if any(b in s for b in BAD_SUBSTRINGS):
        return False
    # Must contain at least 15 Thai characters per space-separated chunk on average? No, Thai has spaces between clauses.
    thai_chars = len(re.findall(r"[\u0E00-\u0E4E]", s))
    if thai_chars < 60:
        return False
    return True


def main():
    rng = random.Random(2028)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    passages = []
    seen = set()

    # 1. Stream clean Thai Wikipedia prose passages (18,000+ unique, natural 6-10s passages)
    print("Streaming clean Thai Wikipedia passages...")
    wiki = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    for art_idx, row in enumerate(wiki):
        if len(passages) >= 18000 or art_idx >= 12000:
            break
        text = row.get("text") or ""
        for para in text.split("\n"):
            para = " ".join(para.split()).strip()
            if len(para) < 70:
                continue
            # Take clean 75-170 char chunks split on spaces
            if is_clean_thai_passage(para):
                if para not in seen:
                    seen.add(para)
                    passages.append(para)
            else:
                # Try taking the first 1-2 clean Thai clauses
                words = para.split(" ")
                buf = ""
                for w in words:
                    cand = (buf + " " + w).strip() if buf else w
                    if len(cand) > 165:
                        if is_clean_thai_passage(buf) and buf not in seen:
                            seen.add(buf)
                            passages.append(buf)
                        buf = w
                    else:
                        buf = cand
                if is_clean_thai_passage(buf) and buf not in seen:
                    seen.add(buf)
                    passages.append(buf)
        if (art_idx + 1) % 2000 == 0:
            print(f"  Scanned {art_idx+1} wiki articles -> {len(passages)} clean Thai passages", flush=True)

    # 2. Build 2-sentence conversational Thai passages from our existing clean Thai sentences
    conv_male, conv_female, conv_neutral = [], [], []
    v7_train = Path("data/extra_v7/train.jsonl")
    if v7_train.exists():
        raw_m, raw_f, raw_n = set(), set(), set()
        for line in v7_train.open("r", encoding="utf-8"):
            r = json.loads(line)
            t = " ".join((r.get("raw_text") or "").split())
            if len(t) < 20 or len(t) > 95:
                continue
            has_m = "ครับ" in t or "ผม" in t
            has_f = "ค่ะ" in t or "คะ" in t or "หนู" in t
            if has_m and not has_f:
                raw_m.add(t)
            elif has_f and not has_m:
                raw_f.add(t)
            elif not has_m and not has_f:
                raw_n.add(t)
        raw_m, raw_f, raw_n = list(raw_m), list(raw_f), list(raw_n)
        for _ in range(1500):
            if len(raw_m) >= 2:
                a, b = rng.sample(raw_m + raw_n, 2)
                c = f"{a} {b}"
                if 65 <= len(c) <= 170:
                    conv_male.append(c)
            if len(raw_f) >= 2:
                a, b = rng.sample(raw_f + raw_n, 2)
                c = f"{a} {b}"
                if 65 <= len(c) <= 170:
                    conv_female.append(c)
            if len(raw_n) >= 2:
                a, b = rng.sample(raw_n, 2)
                c = f"{a} {b}"
                if 65 <= len(c) <= 170:
                    conv_neutral.append(c)

    rng.shuffle(passages)
    payload = {
        "prose": passages,
        "conv_male": list(dict.fromkeys(conv_male)),
        "conv_female": list(dict.fromkeys(conv_female)),
        "conv_neutral": list(dict.fromkeys(conv_neutral)),
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("=" * 68)
    print(f"Thai Text Pool Ready -> {OUT_PATH}")
    print(f"  Prose passages : {len(payload['prose']):,}")
    print(f"  Conv male      : {len(payload['conv_male']):,}")
    print(f"  Conv female    : {len(payload['conv_female']):,}")
    print(f"  Conv neutral   : {len(payload['conv_neutral']):,}")
    print("  Sample prose   :", payload["prose"][0] if payload["prose"] else "")
    print("=" * 68)


if __name__ == "__main__":
    main()
