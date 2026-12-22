# MaFaiTTS (มะไฟ TTS) v1

Open-source **48 kHz Native Thai Voice-Design & Zero-Shot Voice-Cloning TTS**, built by fine-tuning [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) (**Apache 2.0**) with **Direct Hidden-State Distillation + Frozen-DiT LM-Only LoRA** on a **29.91-hour studio-only (zero-ASR) AutoEval-verified Thai Voice-Design dataset**.

- **Pre-trained Model:** [`pythainlp/MaFaiTTS-v1`](https://huggingface.co/pythainlp/MaFaiTTS-v1)
- **Dataset (29.91h, 14,685 clips, 48 kHz):** [`pythainlp/MaFaiTTS-v1-dataset`](https://huggingface.co/datasets/pythainlp/MaFaiTTS-v1-dataset)

### Key Highlights
- **Zero-Translator Native Thai Voice Design:** Understands natural Thai (and English) voice descriptions directly inside `(...)` — controlling gender, age (`เด็ก`, `มัธยมปลาย`, `วัยกลางคน`, `ชายชรา`, `หญิงชรา`), pitch (`เสียงทุ้มต่ำ`, `เสียงสูงใส`), **Thai anime dubbing styles** (`เสียงแบบอนิเมะ`, `พระเอกอนิเมะ`), emotions (`โกรธ`, `เศร้า`, `ร่าเริง`), TV news, documentary narration, and whisper.
- **48 kHz Zero-Shot & Cross-Lingual Voice Cloning:** Because `DiT`, `Proj`, and `AudioVAE` remain 100% frozen during training, VoxCPM2's native zero-shot and cross-lingual voice cloning (`reference_wav_path` and `prompt_wav_path` + `prompt_text`) stays fully intact.
- **100% Studio-Only (Zero-ASR) Dataset:** Zero Common Voice or noisy ASR corpora. Every clip is verified with `VoiceAutoEvaluator` (`sex/child`, `age`, `F0`, `speaking_rate_cps`, `is_whisper`, `UTMOS`, and Whisper Thai `CER`).

---

## Repository Structure

```text
MaFaiTTS/
├── mafai_tts/
│   ├── __init__.py
│   ├── autoeval.py                # VoiceAutoEvaluator (sex/child, age, F0, whisper, UTMOS, Thai CER)
│   └── prompts.py                 # Acoustic-grounded compositional Thai & English prompt expander
├── scripts/
│   ├── 01_build_text_pool.py      # Step 1: Build 20k+ clean Thai prose & conversational passage pool
│   ├── 02_clone_libritts.py       # Step 2: Cross-lingual studio cloning from LibriTTS-R (CC-BY-4.0)
│   ├── 03_clone_jp_anime.py       # Step 3: Cross-lingual anime cloning from MIT ITA + JVNV (CC-BY-SA-4.0)
│   ├── 04_distill_styles.py       # Step 4: Pure 48 kHz self-distillation (child, elderly, emotions, news, doc, anime)
│   ├── 05_assemble_dataset.py     # Step 5: Assemble studio-only JSONL manifests + acoustic prompt expansion
│   ├── 05b_download_hf_dataset.py # Step 5B: (Shortcut) Download pythainlp/MaFaiTTS-v1-dataset from HF Hub
│   ├── 06_package_hf_dataset.py   # Step 6: Package 48 kHz lossless FLAC Parquet shards for HF Hub
│   ├── 07_train_lora.py           # Step 7: Multi-GPU Direct Hidden-State Distillation + Frozen-DiT LM-Only LoRA
│   ├── 08_export_merged.py        # Step 8: Merge LM-Only LoRA into standalone MaFaiTTS-v1 weights
│   ├── run_data_pipeline.sh       # Multi-GPU 4-worker dataset pipeline launcher
│   ├── run_train.sh               # Multi-GPU bf16 training launcher
│   └── infer.py                   # CLI for Native Thai Voice Design + Voice Cloning + AutoEval
├── requirements.txt
├── LICENSE                        # Apache 2.0
└── README.md
```

---

## Installation

```bash
git clone https://github.com/pythainlp/MaFaiTTS.git
cd MaFaiTTS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quickstart: Inference (`pythainlp/MaFaiTTS-v1`)

### 1. Native Thai Voice Design (Zero Translator)
```bash
# Deep male TV news anchor
python3 scripts/infer.py \
  --model pythainlp/MaFaiTTS-v1 \
  --instruct "ผู้ชายวัยกลางคน เสียงทุ้มต่ำ นุ่มลึก จริงจัง แบบผู้ประกาศข่าว" \
  --text "ต่อไปนี้เป็นพยากรณ์อากาศประจำวันนี้" \
  --autoeval -o male_news.wav

# Cute high school anime girl
python3 scripts/infer.py \
  --model pythainlp/MaFaiTTS-v1 \
  --instruct "เด็กผู้หญิงมัธยมปลาย น่ารักสดใส เสียงแบบอนิเมะ" \
  --text "คุณสนใจไปทานข้าวที่บ้านของฉันไหมคะ" \
  --autoeval -o anime_girl.wav

# Angry female emotional acting
python3 scripts/infer.py \
  --model pythainlp/MaFaiTTS-v1 \
  --instruct "หญิงสาว น้ำเสียงโกรธ จริงจัง ดุดัน พูดชัดเจน" \
  --text "หยุดเดี๋ยวนี้นะ ฉันบอกแล้วไงว่าอย่ามายุ่งกับเรื่องนี้" \
  --autoeval -o angry_female.wav
```

### 2. Zero-Shot & Cross-Lingual Voice Cloning
```bash
# Clone any Thai, English, or Japanese 3-8s reference WAV into 48 kHz Thai
python3 scripts/infer.py \
  --model pythainlp/MaFaiTTS-v1 \
  --ref-wav /path/to/reference.wav \
  --text "สวัสดีครับ นี่คือการทดสอบการโคลนเสียงภาษาไทยด้วย MaFaiTTS ครับ" \
  -o cloned.wav
```

### 3. Python API
```python
import soundfile as sf
from voxcpm import VoxCPM

tts = VoxCPM.from_pretrained("pythainlp/MaFaiTTS-v1", load_denoiser=False, optimize=False)

# Voice Design
wav = tts.generate(
    text="(ผู้ชายวัยกลางคน เสียงทุ้มต่ำ นุ่มลึก จริงจัง แบบผู้ประกาศข่าว)ต่อไปนี้เป็นพยากรณ์อากาศประจำวันนี้",
    cfg_value=2.0,
    inference_timesteps=10,
)
sf.write("out.wav", wav, tts.tts_model.sample_rate)
```

---

## Reproducing the Dataset (`pythainlp/MaFaiTTS-v1-dataset`)

### Option A: Download Ready Dataset from Hugging Face Hub (Fast)
```bash
python3 scripts/05b_download_hf_dataset.py \
  --repo-id pythainlp/MaFaiTTS-v1-dataset \
  --out-dir data
```

### Option B: Rebuild the 30-Hour Studio-Only Dataset from Scratch
Runs all 3 open-licensed studio pillars across 2 GPUs (4 parallel workers) with strict `VoiceAutoEvaluator` filtering:
```bash
bash scripts/run_data_pipeline.sh
```
To package into lossless 48 kHz FLAC Parquet shards for Hugging Face Hub:
```bash
python3 scripts/06_package_hf_dataset.py
```

#### Dataset Statistics (`MaFaiTTS-v1-dataset`)
- **Total:** `29.91 hours` (`14,685` unique 48 kHz clips: `14,326` train / `359` val, zero upsampling)
- **Quality:** Mean `UTMOS = 3.34`, Mean Whisper Thai `CER = 0.139`
- **Diversity:** `6,259` unique Thai passages · `10,706` active Thai prompts (`66,801` acoustic-grounded paraphrases)
- **Open-Licensed Sources:**
  - `mythicinfinity/libritts_r` (**CC-BY-4.0**, 300 studio speakers cloned → Thai)
  - `Akjava/QWEN3-TTS-Voice-Clone-100-Japanese-Female-ITA-Corpus-Emotion` (**MIT**, 100 anime/character speakers)
  - `litagin/jvnv_corpus_v1_no_nv` (**CC-BY-SA-4.0**, emotional Japanese seiyuu)
  - `openbmb/VoxCPM2` (**Apache-2.0**, pure 48 kHz self-distillation for child, elderly, news, documentary, emotions, anime & whisper)
  - `wikimedia/wikipedia` Thai prose (**CC-BY-SA-4.0**)

---

## Reproducing Training (`MaFaiTTS-v1`)

We train a **Frozen-DiT LM-Only LoRA** (`enable_lm=True, enable_dit=False, enable_proj=False`, `r=32, alpha=64`, `43.1M` trainable parameters = `1.77%`) using **Direct Hidden-State Distillation**:
- A `no_grad` teacher pass (LoRA disabled via `set_enabled(False)`) extracts Base `openbmb/VoxCPM2`'s exact DiT conditioning vectors (`dit_hidden`) on English prompts `({en_instruct}){text}`.
- The student pass (LM-Only LoRA enabled) runs on native Thai prompts `({th_instruct}){text}` and optimizes `diff_loss + stop_loss + 2.5 * (MSE + 2 * Cosine)(dit_hidden_student, dit_hidden_teacher)`.
- Live single-shot 12-prompt Native-Thai `VoiceAutoEvaluator` runs after every epoch.

```bash
# Train 4 epochs on 2x 24 GB GPUs (batch=1, grad_accum=8, eff_batch=16, lr=1.5e-4, ~85 min)
bash scripts/run_train.sh 2 4 1 8 1.5e-4

# Merge best LM-Only LoRA checkpoint into standalone VoxCPM2 weights
python3 scripts/08_export_merged.py \
  --base-model openbmb/VoxCPM2 \
  --lora-dir checkpoints/best \
  --out-dir hf_release/MaFaiTTS-v1
```

---

## License
- **Code & Model Weights (`MaFaiTTS-v1`):** Apache 2.0 (matching `openbmb/VoxCPM2`)
- **Dataset (`MaFaiTTS-v1-dataset`):** CC-BY-SA-4.0
