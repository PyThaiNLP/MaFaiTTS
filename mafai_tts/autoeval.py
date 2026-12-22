#!/usr/bin/env python3
"""Automated Voice-Design Evaluator (autoeval_voice.py).

Predicts directly from any speech WAV file:
  - sex / gender class: female | male | child (with probabilities via audeering wav2vec2 age-gender)
  - age_years: continuous predicted speaker age (0-100) + age_group bucket
  - f0_median_hz / f0_mean_hz: pitch in Hz + gender-relative pitch level
  - is_whisper / voiced_ratio / spectral_flatness: whisper vs full-voice detection
  - speaking_rate_cps / speed_label: measured speaking pace (when reference text is given)
  - utmos: perceptual human naturalness & cleanliness (1.0 - 5.0 via SpeechMOS UTMOS22)
  - cer / asr_text: Thai pronunciation accuracy (via Whisper Thai ASR, when ref text is given)

Can be imported as `VoiceAutoEvaluator` or run as a CLI on single WAVs / directories / JSONL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from transformers import (
    Wav2Vec2Config,
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

AGE_GENDER_MODEL_ID = "audeering/wav2vec2-large-robust-24-ft-age-gender"


class _RegressionHead(nn.Module):
    def __init__(self, config: Wav2Vec2Config, num_labels: int):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    """Official audeering wav2vec2 age + gender (female/male/child) speech predictor."""

    all_tied_weights_keys = {}

    def __init__(self, config: Wav2Vec2Config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = _RegressionHead(config, num_labels=1)
        self.gender = _RegressionHead(config, num_labels=3)
        self.post_init()

    def forward(self, input_values: torch.Tensor):
        outputs = self.wav2vec2(input_values)
        hidden_states = torch.mean(outputs[0], dim=1)
        logits_age = self.age(hidden_states)
        logits_gender = torch.softmax(self.gender(hidden_states), dim=1)
        return hidden_states, logits_age, logits_gender


def map_age_bucket(age_years: float, p_child: float) -> str:
    if p_child >= 0.40 or age_years < 14.5:
        return "child"
    if age_years < 21.0:
        return "teenager"
    if age_years < 38.0:
        return "young adult"
    if age_years < 56.0:
        return "middle-aged"
    return "elderly"


def classify_pitch(f0_hz: float, sex: str) -> str:
    if f0_hz <= 0:
        return "unvoiced/whisper"
    if sex == "male":
        if f0_hz < 115:
            return "very low pitch"
        if f0_hz < 138:
            return "low pitch"
        if f0_hz < 168:
            return "moderate pitch"
        if f0_hz < 200:
            return "high pitch"
        return "very high pitch"
    else:
        if f0_hz < 185:
            return "very low pitch"
        if f0_hz < 212:
            return "low pitch"
        if f0_hz < 248:
            return "moderate pitch"
        if f0_hz < 290:
            return "high pitch"
        return "very high pitch"


class VoiceAutoEvaluator:
    """All-in-one GPU voice attribute + quality evaluator."""

    def __init__(
        self,
        device: str = "cuda:0",
        load_utmos: bool = True,
        load_whisper: bool = True,
        whisper_model_id: str = "openai/whisper-base",
    ):
        self.device = device

        # 1. Age + Gender model (audeering wav2vec2)
        self.ag_proc = Wav2Vec2Processor.from_pretrained(AGE_GENDER_MODEL_ID)
        self.ag_model = AgeGenderModel.from_pretrained(AGE_GENDER_MODEL_ID).to(device).eval()

        # 2. UTMOS22 perceptual naturalness
        self.utmos = None
        if load_utmos:
            self.utmos = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            ).to(device).eval()

        # 3. Whisper Thai ASR
        self.whisper_proc = None
        self.whisper_model = None
        self.forced_ids = None
        if load_whisper:
            self.whisper_proc = WhisperProcessor.from_pretrained(whisper_model_id)
            self.whisper_model = WhisperForConditionalGeneration.from_pretrained(
                whisper_model_id, torch_dtype=torch.float16 if "cuda" in device else torch.float32
            ).to(device).eval()
            self.forced_ids = self.whisper_proc.get_decoder_prompt_ids(language="th", task="transcribe")

    @staticmethod
    def load_16k(wav_path: str | Path) -> tuple[np.ndarray, float]:
        w, sr = sf.read(str(wav_path), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        dur = len(w) / float(sr)
        if sr != 16000:
            w = torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy()
        return w.astype(np.float32), dur

    @torch.inference_mode()
    def evaluate_wav(self, wav_path: str | Path, ref_text: Optional[str] = None) -> Dict:
        w16, dur = self.load_16k(wav_path)
        rms = float(np.sqrt(np.mean(w16 ** 2))) if len(w16) > 0 else 0.0

        # 1. Age + Gender prediction (cap to 12s to avoid excess memory)
        w_ag = w16[: 16000 * 12]
        ag_in = self.ag_proc(w_ag, sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        _, logits_age, probs_gender = self.ag_model(ag_in)
        age_years = float(np.clip(logits_age[0, 0].item() * 100.0, 0.0, 100.0))
        p_female, p_male, p_child = [float(x) for x in probs_gender[0].tolist()]

        # Primary class from [female, male, child]
        if p_child >= max(p_female, p_male):
            ag_class = "child"
            sex = "female" if p_female >= p_male else "male"
        else:
            ag_class = "female" if p_female >= p_male else "male"
            sex = ag_class
        age_bucket = map_age_bucket(age_years, p_child)

        # 2. Pitch (F0) & Whisper/Breathiness acoustics
        f0 = librosa.yin(w16, fmin=55, fmax=550, sr=16000, frame_length=1024, hop_length=256)
        # Active speech frames (above -35 dB relative to peak)
        frame_rms = librosa.feature.rms(y=w16, frame_length=1024, hop_length=256)[0]
        active_mask = frame_rms > max(float(np.max(frame_rms)) * 0.08, 1e-4)
        min_len = min(len(f0), len(active_mask))
        f0 = f0[:min_len]
        active_mask = active_mask[:min_len]

        voiced_mask = active_mask & (f0 > 60.0) & (f0 < 520.0)
        voiced_ratio = float(np.sum(voiced_mask) / max(np.sum(active_mask), 1))
        voiced_f0 = f0[voiced_mask]
        f0_median = float(np.median(voiced_f0)) if len(voiced_f0) >= 5 else 0.0
        f0_mean = float(np.mean(voiced_f0)) if len(voiced_f0) >= 5 else 0.0

        flatness = librosa.feature.spectral_flatness(y=w16, n_fft=1024, hop_length=256)[0][:min_len]
        active_flatness = float(np.mean(flatness[active_mask])) if np.any(active_mask) else 0.0
        # Whisper typically has high spectral flatness (>0.035) or very low voiced ratio (<0.42) + softer RMS
        is_whisper = bool((active_flatness > 0.045) or (voiced_ratio < 0.38 and rms < 0.07))

        # 3. UTMOS
        utmos_score = None
        if self.utmos is not None:
            t = torch.from_numpy(w16).unsqueeze(0).to(self.device)
            utmos_score = round(float(self.utmos(t, 16000).item()), 3)

        # 4. Whisper Thai ASR + CER + Speaking Rate
        asr_text = None
        cer = None
        cps = None
        speed_label = None
        if self.whisper_model is not None:
            dtype = torch.float16 if "cuda" in self.device else torch.float32
            inp = self.whisper_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(
                device=self.device, dtype=dtype
            )
            pred_ids = self.whisper_model.generate(
                inp, forced_decoder_ids=self.forced_ids, max_new_tokens=160
            )
            asr_text = self.whisper_proc.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            if ref_text:
                c_ref = ref_text.replace(" ", "")
                c_hyp = asr_text.replace(" ", "")
                cer = round(float(jiwer.cer(c_ref, c_hyp)) if (c_ref and c_hyp) else 1.0, 4)
                cps = round(len(c_ref) / max(dur, 0.1), 2)
                speed_label = "slow" if cps < 10.5 else ("fast" if cps > 15.2 else "moderate")

        return {
            "wav": str(wav_path),
            "duration_sec": round(dur, 2),
            "rms": round(rms, 4),
            "pred_class": ag_class,       # female | male | child
            "pred_sex": sex,              # female | male
            "p_female": round(p_female, 3),
            "p_male": round(p_male, 3),
            "p_child": round(p_child, 3),
            "pred_age_years": round(age_years, 1),
            "pred_age_bucket": age_bucket,
            "f0_median_hz": round(f0_median, 1),
            "f0_mean_hz": round(f0_mean, 1),
            "pitch_level": classify_pitch(f0_median, sex),
            "voiced_ratio": round(voiced_ratio, 3),
            "spectral_flatness": round(active_flatness, 4),
            "is_whisper": is_whisper,
            "utmos": utmos_score,
            "cer": cer,
            "speaking_rate_cps": cps,
            "speed_label": speed_label,
            "asr_text": asr_text,
        }


def main():
    parser = argparse.ArgumentParser(description="Auto-evaluate voice attributes (sex, age, F0, whisper, UTMOS, CER)")
    parser.add_argument("--wav", type=Path, default=None, help="Single WAV file to evaluate")
    parser.add_argument("--dir", type=Path, default=None, help="Directory of WAV files to evaluate")
    parser.add_argument("--ref-text", type=str, default=None, help="Optional reference Thai text for CER")
    parser.add_argument("--no-whisper", action="store_true")
    parser.add_argument("--no-utmos", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    evaluator = VoiceAutoEvaluator(
        device=args.device,
        load_utmos=not args.no_utmos,
        load_whisper=not args.no_whisper,
    )

    paths: List[Path] = []
    if args.wav:
        paths = [args.wav]
    elif args.dir:
        paths = sorted(args.dir.glob("*.wav"))
    else:
        raise ValueError("Provide --wav or --dir")

    results = []
    for p in paths:
        res = evaluator.evaluate_wav(p, ref_text=args.ref_text)
        results.append(res)
        print(
            f"{p.name:32s} | cls={res['pred_class']:6s} (F={res['p_female']:.2f},M={res['p_male']:.2f},C={res['p_child']:.2f}) "
            f"| age={res['pred_age_years']:4.1f}y ({res['pred_age_bucket']:11s}) | F0={res['f0_median_hz']:5.1f}Hz "
            f"| whisp={str(res['is_whisper']):5s} | UTMOS={str(res['utmos']):5s} | CER={str(res['cer'])}"
        )

    if args.out_json:
        args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
