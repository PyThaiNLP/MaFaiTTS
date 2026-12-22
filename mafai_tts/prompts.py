"""Acoustic-grounded compositional Thai & English voice-design prompt generator."""

from __future__ import annotations

import random
from typing import Any

TH_IDENTITY_MAP = {
    ("male", "child"): ["เด็กผู้ชายวัยประถม", "เด็กชายตัวเล็กๆ", "หนูน้อยผู้ชาย", "เด็กผู้ชายอายุ 7-9 ขวบ", "เด็กชาย", "น้องชายวัยเด็ก"],
    ("female", "child"): ["เด็กผู้หญิงวัยประถม", "เด็กหญิงตัวเล็กๆ", "หนูน้อยผู้หญิง", "เด็กผู้หญิงอายุ 6-8 ขวบ", "เด็กหญิง", "น้องสาววัยเด็ก"],
    ("male", "teenager"): ["ผู้ชายวัยรุ่น", "เด็กหนุ่มมัธยมปลาย", "ชายวัยรุ่น", "วัยรุ่นชาย", "นักเรียนชายม.ปลาย", "เด็กหนุ่ม"],
    ("female", "teenager"): ["ผู้หญิงวัยรุ่น", "เด็กสาวมัธยมปลาย", "หญิงวัยรุ่น", "วัยรุ่นหญิง", "เด็กผู้หญิงมัธยมปลาย", "สาวน้อยม.ปลาย"],
    ("male", "young adult"): ["ชายหนุ่ม", "ผู้ชายวัยทำงาน", "ผู้ชายวัยผู้ใหญ่ตอนต้น", "หนุ่มวัย 25-30 ปี", "ผู้ชาย", "ชายหนุ่มสุภาพ"],
    ("female", "young adult"): ["หญิงสาว", "ผู้หญิงวัยทำงาน", "ผู้หญิงวัยผู้ใหญ่ตอนต้น", "สาววัย 25-30 ปี", "ผู้หญิง", "หญิงสาวสุภาพ"],
    ("male", "middle-aged"): ["ผู้ชายวัยกลางคน", "ชายวัยกลางคน", "คุณลุงวัยกลางคน", "ผู้ชายอายุ 40-50 ปี", "ชายผู้ใหญ่สุขุม"],
    ("female", "middle-aged"): ["ผู้หญิงวัยกลางคน", "หญิงวัยกลางคน", "คุณป้าวัยกลางคน", "ผู้หญิงอายุ 40-50 ปี", "หญิงผู้ใหญ่อบอุ่น"],
    ("male", "elderly"): ["ชายชราอายุมาก", "ชายสูงอายุ", "คุณตาอายุ 70 ปี", "คุณปู่ชรา", "ผู้สูงอายุชาย", "คนแก่ผู้ชายใจดี"],
    ("female", "elderly"): ["หญิงชราสูงอายุ", "หญิงสูงอายุ", "คุณยายอายุ 70 ปี", "คุณย่าชรา", "ผู้สูงอายุหญิง", "คนแก่ผู้หญิงใจดี"],
}

TH_ANIME_IDENTITY_MAP = {
    "anime_hs_girl": ["เด็กผู้หญิงมัธยมปลาย", "เด็กสาวมัธยมปลาย", "นักเรียนหญิงม.ปลาย", "นางเอกอนิเมะวัยมัธยมปลาย", "สาวน้อยมัธยมปลาย", "สาวมัธยมปลาย"],
    "anime_jp_hs_girl": ["เด็กผู้หญิงมัธยมปลาย", "เด็กสาวมัธยมปลาย", "นักเรียนหญิงม.ปลาย", "สาวน้อยอนิเมะม.ปลาย", "นางเอกอนิเมะ"],
    "anime_genki_girl": ["เด็กสาวอนิเมะสุดร่าเริง", "สาวน้อยอนิเมะสายสดใส", "เด็กผู้หญิงมัธยมปลายขี้เล่น", "ตัวละครหญิงอนิเมะพลังงานสูง"],
    "anime_oneesan": ["พี่สาวอนิเมะใจดี", "พี่สาวคนสวยสไตล์อนิเมะ", "สาวอนิเมะวัยผู้ใหญ่", "ตัวละครพี่สาวอนิเมะ"],
    "anime_jp_oneesan": ["พี่สาวอนิเมะใจดี", "ผู้หญิงสวยสไตล์อนิเมะ", "สาวอนิเมะนุ่มนวล", "พี่สาวอนิเมะอ่อนโยน"],
    "anime_chibi_loli": ["น้องสาวตัวเล็กแบบอนิเมะ", "เด็กหญิงตัวจิ๋วสไตล์อนิเมะ", "หนูน้อยอนิเมะแบ๊วๆ", "ตัวละครเด็กหญิงอนิเมะ"],
    "anime_shonen_boy": ["เด็กหนุ่มมัธยมปลายแบบอนิเมะ", "พระเอกอนิเมะวัยรุ่น", "เด็กผู้ชายมัธยมปลายโชเน็น", "นักเรียนชายม.ปลายอนิเมะ"],
    "anime_ikemen_male": ["พระเอกอนิเมะหนุ่มหล่อ", "ผู้ชายอนิเมะสุดเท่", "ตัวละครชายหล่อสไตล์อนิเมะ", "หนุ่มอนิเมะสายคูล"],
    "anime_jp_male": ["พระเอกอนิเมะหนุ่มหล่อ", "ตัวละครชายสไตล์อนิเมะ", "เด็กหนุ่มอนิเมะ", "หนุ่มอนิเมะเสียงหล่อ"],
}

TH_STYLE_PHRASES = {
    "anime": ["เสียงแบบอนิเมะ", "แบบพากย์อนิเมะ", "สไตล์อนิเมะญี่ปุ่น", "แบบตัวละครอนิเมะ", "น่ารักสดใส เสียงแบบอนิเมะ", "แบบนักพากย์อนิเมะ"],
    "news": ["จริงจัง แบบผู้ประกาศข่าว", "น่าเชื่อถือ เป็นทางการ แบบผู้ประกาศข่าวโทรทัศน์", "หนักแน่น สุขุม แบบผู้บรรยายข่าว", "ทางการ ชัดถ้อยชัดคำ"],
    "documentary": ["อบอุ่น สุขุม แบบผู้บรรยายสารคดี", "นุ่มนวล น่าฟัง แบบโฮสต์พอดแคสต์", "ใจเย็น ชัดเจน แบบเล่าเรื่องสารคดี", "ผ่อนคลาย แบบอ่านหนังสือเสียง"],
    "angry": ["น้ำเสียงโกรธ จริงจัง ดุดัน", "หงุดหงิด เสียงเข้ม แข็งกร้าว", "ไม่พอใจ เสียงดุ มีอารมณ์โกรธ", "ตะโกนเล็กน้อย น้ำเสียงโกรธเกรี้ยว"],
    "sad": ["น้ำเสียงเศร้า หดหู่ อ่อนแรง", "เสียงสั่นเครือ เศร้าสร้อย เหงาใจ", "แผ่วเบา เศร้าใจ สะเทือนอารมณ์", "โทนเสียงเศร้าๆ นุ่มนวลชวนสงสาร"],
    "happy": ["ร่าเริง สดใส ตื่นเต้น มีความสุข", "น้ำเสียงยิ้มแย้ม เบิกบาน มีชีวิตชีวา", "กระตือรือร้น สนุกสนาน เต็มไปด้วยพลังบวก", "สดใสร่าเริง ดีใจอย่างเห็นได้ชัด"],
    "whisper": ["กระซิบเบาๆ ลึกลับ ใกล้ไมโครโฟน", "เสียงกระซิบแผ่วเบา นุ่มนวล แบบ ASMR", "พูดกระซิบข้างหู เบาหวิว ชวนผ่อนคลาย", "กระซิบเงียบๆ อย่างลึกลับ"],
    "normal": ["เป็นธรรมชาติ ชัดเจน", "อบอุ่น เป็นกันเอง ฟังสบาย", "สุภาพ ชัดถ้อยชัดคำ", "สดใส ฟังง่าย เป็นธรรมชาติ"],
}

EN_STYLE_PHRASES = {
    "anime": ["expressive Japanese anime dubbing style", "cute bright anime character acting", "Japanese anime voice actor style"],
    "news": ["serious authoritative news anchor style", "formal trustworthy TV broadcaster delivery"],
    "documentary": ["calm resonant documentary narrator style", "warm soothing podcast and audiobook narration"],
    "angry": ["angry, stern, frustrated tone with strong emotion", "sharp intense irritated delivery"],
    "sad": ["sad, melancholic, softly emotional tone", "gentle sorrowful heartbroken delivery"],
    "happy": ["excited, joyful, cheerful and energetic tone", "bright enthusiastic happy delivery"],
    "whisper": ["whispering very softly and breathily close to the microphone", "hushed airy ASMR whisper"],
    "normal": ["natural, clear, friendly conversational tone", "warm, polite, balanced delivery"],
}


def acoustic_pitch_phrases(f0: float, gender: str) -> tuple[list[str], list[str]]:
    if f0 <= 0:
        return (["โทนเสียงเป็นธรรมชาติ"], ["natural pitch"])
    if gender == "male":
        if f0 < 120:
            return (["เสียงทุ้มต่ำมาก นุ่มลึก", "เสียงทุ้มใหญ่ ต่ำลึก", "โทนเสียงต่ำทุ้มนุ่ม"], ["very deep low-pitched baritone voice", "deep resonant bass voice"])
        elif f0 < 155:
            return (["เสียงทุ้มต่ำ นุ่มนวล", "เสียงทุ้มชัดเจน", "โทนเสียงทุ้มพอดี"], ["deep warm low-pitched voice", "rich baritone voice"])
        elif f0 < 220:
            return (["เสียงกลางๆ ชัดเจน", "โทนเสียงหนุ่มใส", "เสียงไม่ทุ้มมาก"], ["medium clear youthful pitch", "balanced natural male pitch"])
        else:
            return (["เสียงสูงใสแบบเด็ก", "เสียงเล็กแหลมสดใส"], ["high-pitched bright child voice", "very high youthful pitch"])
    else:
        if f0 >= 300:
            return (["เสียงสูงใส แหลมน่ารัก", "เสียงสูงสดใส แบ๊วๆ", "เสียงเล็กแหลมหวานใส"], ["very high-pitched sweet bright voice", "high cute crystalline pitch"])
        elif f0 >= 230:
            return (["เสียงใส สดใส โทนสูงปานกลาง", "เสียงหวานใส น่ารัก", "โทนเสียงสูงนิดๆ สดใส"], ["bright clear high-medium pitch", "sweet lively high pitch"])
        elif f0 >= 175:
            return (["เสียงหวานนุ่มนวล โทนกลาง", "เสียงอบอุ่น นุ่มละมุน", "โทนเสียงกลางๆ ฟังสบาย"], ["warm smooth medium pitch", "gentle melodic female voice"])
        else:
            return (["เสียงนุ่มทุ้ม อบอุ่นมีอายุ", "เสียงต่ำนุ่ม สุขุม"], ["warm low-pitched mature female voice", "soft deep gentle female voice"])


def acoustic_speed_phrases(cps: float) -> tuple[list[str], list[str]]:
    if cps <= 0:
        return (["พูดจังหวะปกติ"], ["natural normal pace"])
    if cps < 10.5:
        return (["พูดช้าๆ เนิบๆ ชัดเจน", "จังหวะช้า สบายๆ", "พูดช้าๆ ค่อยเป็นค่อยไป"], ["speaking slowly and clearly", "slow relaxed pace"])
    elif cps <= 15.5:
        return (["พูดปกติ ชัดถ้อยชัดคำ", "จังหวะปกติ เป็นธรรมชาติ", "พูดความเร็วพอดี"], ["speaking at a natural normal pace", "clear steady pace"])
    else:
        return (["พูดค่อนข้างเร็ว กระฉับกระเฉง", "จังหวะเร็ว คล่องแคล่ว", "พูดไว สดใสมีพลัง"], ["speaking briskly and energetically", "lively fast-paced delivery"])


def build_compositional_prompts(rec: dict[str, Any], rng: random.Random) -> tuple[list[str], list[str]]:
    """Generate 24 diverse, acoustic-grounded Thai & 8 English prompt paraphrases per clip."""
    ae = rec.get("autoeval") or {}
    f0 = float(ae.get("f0_median_hz") or 0.0)
    cps = float(ae.get("speaking_rate_cps") or 0.0)
    gender = rec.get("gender", "female")
    age = rec.get("age", "young adult")
    style = rec.get("style", "normal")
    arch = rec.get("archetype", "")

    if style == "anime" and arch in TH_ANIME_IDENTITY_MAP:
        th_ids = TH_ANIME_IDENTITY_MAP[arch]
    else:
        th_ids = TH_IDENTITY_MAP.get((gender, age), ["ผู้พูดภาษาไทย"])

    th_pitches, en_pitches = acoustic_pitch_phrases(f0, gender)
    th_speeds, en_speeds = acoustic_speed_phrases(cps)
    th_styles = TH_STYLE_PHRASES.get(style, TH_STYLE_PHRASES["normal"])
    en_styles = EN_STYLE_PHRASES.get(style, EN_STYLE_PHRASES["normal"])

    th_set: list[str] = []
    for p in (rec.get("paraphrases_th") or []):
        if p and p.strip() not in th_set:
            th_set.append(p.strip())
    if rec.get("description_th") and rec["description_th"].strip() not in th_set:
        th_set.append(rec["description_th"].strip())

    for _ in range(36):
        if len(th_set) >= 24:
            break
        ident = rng.choice(th_ids)
        pit = rng.choice(th_pitches)
        spd = rng.choice(th_speeds)
        sty = rng.choice(th_styles)
        pat = rng.randint(0, 4)
        if pat == 0:
            cand = f"{ident} {pit} {sty} {spd}"
        elif pat == 1:
            cand = f"{ident} {sty} {pit}"
        elif pat == 2:
            cand = f"เสียง{ident} {pit} {spd} {sty}"
        elif pat == 3:
            cand = f"{ident} {spd} {pit} {sty}"
        else:
            cand = f"{ident} {pit} {sty}"
        cand = " ".join(cand.split())
        if cand not in th_set:
            th_set.append(cand)

    en_set: list[str] = []
    for p in (rec.get("paraphrases_en") or []):
        if p and p.strip() not in en_set:
            en_set.append(p.strip())
    if rec.get("description_en") and rec["description_en"].strip() not in en_set:
        en_set.append(rec["description_en"].strip())

    for _ in range(12):
        if len(en_set) >= 8:
            break
        cand = f"A {age} {gender} with a {rng.choice(en_pitches)}, {rng.choice(en_styles)}, {rng.choice(en_speeds)}"
        if cand not in en_set:
            en_set.append(cand)

    return th_set, en_set
