#!/usr/bin/env python3
"""VoxCPM2 Thai Voice-Design v5: Direct Hidden-State Distillation + Frozen-DiT LM-Only LoRA.

Zero-translator native Thai Voice Design!
For every training clip (audio + raw_text + th_instruct + en_instruct):
  1. Teacher pass (torch.no_grad, LoRA disabled via set_enabled(False)):
     Runs Base VoxCPM2 on `({en_instruct}){raw_text}` + audio -> extracts exact `dit_hidden`
     conditioning vectors at every audio frame position (`loss_mask > 0.5`).
  2. Student pass (LM-Only LoRA enabled, DiT & Proj FROZEN):
     Runs on native Thai `({th_instruct}){raw_text}` + audio -> computes:
       - Direct hidden-state distillation loss (MSE + 2 * Cosine distance on `dit_hidden`)
       - Standard `diff_loss + stop_loss`
  3. Live per-epoch SINGLE-SHOT (best-of-1, ZERO translator!) VoiceAutoEvaluator on 8 native Thai prompts.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from accelerate import Accelerator
from einops import rearrange
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from voxcpm import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model
from voxcpm.modules.layers.lora import LoRALinear
from voxcpm.training.data import BatchProcessor, HFVoxCPMDataset

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from mafai_tts.autoeval import VoiceAutoEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainVoxCPM2ThaiVDv5")

SHOWCASE_TESTS_TH = [
    (
        "01_male_news_th.wav",
        "ผู้ชายวัยกลางคน เสียงทุ้มต่ำ นุ่มลึก จริงจัง แบบผู้ประกาศข่าว",
        "ต่อไปนี้เป็นพยากรณ์อากาศประจำวันนี้",
        {"exp_class": "male", "exp_whisper": False},
    ),
    (
        "02_boy_th.wav",
        "เด็กผู้ชายวัยประถม สดใส พูดปกติ เสียงชัดเจน",
        "สวัสดีครับ วันนี้อากาศดีมากเลยนะครับ ออกไปเดินเล่นกันไหมครับ",
        {"exp_class": "child", "exp_whisper": False},
    ),
    (
        "03_girl_th.wav",
        "เด็กผู้หญิงวัยประถม สดใส พูดช้าๆ",
        "สวัสดีค่ะ วันนี้อากาศดีมากเลยนะคะ ออกไปเดินเล่นกันไหมคะ",
        {"exp_class": "child", "exp_whisper": False},
    ),
    (
        "04_elderly_male_th.wav",
        "ชายชราอายุมาก เสียงแหบทุ้ม อบอุ่น พูดช้าๆ แบบคุณตาเล่าเรื่อง",
        "สมัยก่อนแถวนี้ยังมีทุ่งนากว้างใหญ่ อากาศเย็นสบายมากเลยหลานเอ๊ย",
        {"exp_class": "male", "exp_whisper": False},
    ),
    (
        "05_elderly_female_th.wav",
        "หญิงชราสูงอายุ เสียงอบอุ่นใจดี แบบคุณยายพูดช้าๆ",
        "ทานข้าวหรือยังลูก วันนี้ยายทำแกงเขียวหวานของโปรดไว้ให้ด้วยนะ",
        {"exp_class": "female", "exp_whisper": False},
    ),
    (
        "06_female_whisper_th.wav",
        "ผู้หญิงวัยรุ่น กระซิบเบาๆ ลึกลับ ใกล้ไมโครโฟน",
        "เบาๆ นะคะ อย่าเพิ่งบอกใครเรื่องนี้ เดี๋ยวคนอื่นจะได้ยินค่ะ",
        {"exp_class": "female", "exp_whisper": True},
    ),
    (
        "07_young_male_th.wav",
        "ชายหนุ่ม เสียงนุ่ม อบอุ่น พูดชัดเจน เป็นธรรมชาติ",
        "ขอบคุณทุกคนมากนะครับที่ติดตามรับชมรายการของเราในวันนี้",
        {"exp_class": "male", "exp_whisper": False},
    ),
    (
        "08_young_female_th.wav",
        "หญิงสาว เสียงหวาน นุ่มนวล พูดชัดเจน เป็นธรรมชาติ",
        "ยินดีต้อนรับเข้าสู่บริการข้อมูลอัตโนมัติค่ะ มีอะไรให้ช่วยไหมคะ",
        {"exp_class": "female", "exp_whisper": False},
    ),
    (
        "09_anime_hs_girl_th.wav",
        "เด็กผู้หญิงมัธยมปลาย น่ารักสดใส เสียงแบบอนิเมะ",
        "คุณสนใจไปทานข้าวที่บ้านของฉันไหมคะ",
        {"exp_class": ["female", "child"], "exp_whisper": False},
    ),
    (
        "10_anime_ikemen_th.wav",
        "พระเอกอนิเมะหนุ่มหล่อ เสียงทุ้มนุ่ม เท่ สุขุม แบบพากย์อนิเมะ",
        "ไม่ต้องห่วงนะ ไม่ว่าจะเกิดอะไรขึ้น ฉันจะปกป้องเธอเอง",
        {"exp_class": "male", "exp_whisper": False},
    ),
    (
        "11_angry_female_th.wav",
        "หญิงสาว น้ำเสียงโกรธ จริงจัง ดุดัน พูดชัดเจน",
        "หยุดเดี๋ยวนี้นะ ฉันบอกแล้วไงว่าอย่ามายุ่งกับเรื่องนี้",
        {"exp_class": "female", "exp_whisper": False},
    ),
    (
        "12_documentary_male_th.wav",
        "ผู้ชายวัยกลางคน เสียงทุ้มต่ำ นุ่มลึก อบอุ่น สุขุม แบบผู้บรรยายสารคดี",
        "ในผืนป่าดิบชื้นอันกว้างใหญ่แห่งนี้ เต็มไปด้วยสิ่งมีชีวิตหายากนับพันสายพันธุ์",
        {"exp_class": "male", "exp_whisper": False},
    ),
]


def set_all_lora_enabled(model: torch.nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.set_enabled(enabled)


class PairedDistillDataset(Dataset):
    """Returns BOTH student (Thai or replay EN or uncond) AND teacher (EN) tokenized inputs for the same audio."""

    def __init__(
        self,
        manifest_path: Path,
        tokenizer,
        sample_rate: int = 16000,
        is_train: bool = True,
        uncond_drop_prob: float = 0.08,
        en_replay_prob: float = 0.12,
    ):
        self.text_tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.is_train = is_train
        self.uncond_drop_prob = uncond_drop_prob if is_train else 0.0
        self.en_replay_prob = en_replay_prob if is_train else 0.0
        self.rows: List[Dict] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        raw_text = r["raw_text"].strip()
        th_list = r.get("paraphrases_th") or ([r["description_th"]] if r.get("description_th") else [])
        en_list = r.get("paraphrases_en") or ([r["description_en"]] if r.get("description_en") else [])

        th_desc = (random.choice(th_list) if self.is_train else th_list[0]).strip() if th_list else ""
        en_desc = (random.choice(en_list) if self.is_train else en_list[0]).strip() if en_list else ""

        do_distill = bool(en_desc) and bool(th_desc)
        p = random.random() if self.is_train else 1.0

        if self.is_train and p < self.uncond_drop_prob:
            student_text = raw_text
            do_distill = False
        elif self.is_train and p < (self.uncond_drop_prob + self.en_replay_prob) and en_desc:
            student_text = f"({en_desc}){raw_text}"
        else:
            student_text = f"({th_desc}){raw_text}" if th_desc else raw_text

        teacher_text = f"({en_desc}){raw_text}" if en_desc else student_text

        wav, sr = sf.read(r["audio"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, self.sample_rate).numpy()

        return {
            "student": {
                "text_ids": self.text_tokenizer(student_text),
                "audio_array": wav,
                "audio_sampling_rate": self.sample_rate,
                "dataset_id": 0,
                "is_prompt": False,
            },
            "teacher": {
                "text_ids": self.text_tokenizer(teacher_text),
                "audio_array": wav,
                "audio_sampling_rate": self.sample_rate,
                "dataset_id": 0,
                "is_prompt": False,
            },
            "do_distill": do_distill,
        }


def paired_collate_fn(batch: List[Dict]) -> Dict:
    return {
        "student": HFVoxCPMDataset.collate_fn([b["student"] for b in batch]),
        "teacher": HFVoxCPMDataset.collate_fn([b["teacher"] for b in batch]),
        "do_distill": [b["do_distill"] for b in batch],
    }


def extract_dit_hidden_and_losses(
    raw_model: VoxCPM2Model,
    packed: Dict[str, torch.Tensor],
    progress: float,
    compute_losses: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run VoxCPM2Model LM + Residual LM -> dit_hidden [B, T, C_dit], plus optional diff/stop losses."""
    device = raw_model.device
    target_dtype = raw_model._dtype()

    text_tokens = packed["text_tokens"].to(device, dtype=torch.long)
    text_mask = packed["text_mask"].to(device, dtype=target_dtype)
    audio_feats = packed["audio_feats"].to(device, dtype=target_dtype)
    audio_mask = packed["audio_mask"].to(device, dtype=target_dtype)
    loss_mask = packed["loss_mask"].to(device, dtype=target_dtype)
    labels = packed["labels"].to(device, dtype=torch.long)

    feat_embed = raw_model.feat_encoder(audio_feats)
    feat_embed = raw_model.enc_to_lm_proj(feat_embed)

    scale_emb = getattr(raw_model.config.lm_config, "scale_emb", 1.0)
    if not getattr(raw_model.config.lm_config, "use_mup", False):
        scale_emb = 1.0
    text_embed = raw_model.base_lm.embed_tokens(text_tokens) * scale_emb
    combined_embed = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed

    enc_outputs, _ = raw_model.base_lm(inputs_embeds=combined_embed, is_causal=True)
    enc_outputs = enc_outputs.to(target_dtype)
    enc_outputs = raw_model.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
    lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)

    residual_inputs = raw_model.fusion_concat_proj(
        torch.cat((enc_outputs, audio_mask.unsqueeze(-1) * feat_embed), dim=-1)
    )
    residual_outputs, _ = raw_model.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
    residual_outputs = residual_outputs.to(target_dtype)
    residual_hidden = torch.cat(
        (torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]),
        dim=1,
    )

    dit_hidden_3d = torch.cat((raw_model.lm_to_dit_proj(lm_hidden), raw_model.res_to_dit_proj(residual_hidden)), dim=-1)

    if not compute_losses:
        return dit_hidden_3d, loss_mask, None, None

    dit_hidden_2d = rearrange(dit_hidden_3d, "b t c -> (b t) c")
    feat_gt = rearrange(audio_feats, "b t p d -> (b t) p d")
    feat_cond = torch.cat((torch.zeros_like(audio_feats[:, 0:1, ...]), audio_feats[:, :-1, ...]), dim=1)
    feat_cond = rearrange(feat_cond, "b t p d -> (b t) p d")

    loss_seq_mask = loss_mask.unsqueeze(-1).repeat(1, 1, raw_model.patch_size)
    loss_seq_mask = rearrange(loss_seq_mask, "b t p -> (b t) p 1").to(target_dtype)

    diff_loss = raw_model.feat_decoder.compute_loss(
        feat_gt.transpose(1, 2).contiguous(),
        dit_hidden_2d,
        cond=feat_cond.transpose(1, 2).contiguous(),
        tgt_mask=loss_seq_mask.transpose(1, 2).contiguous(),
        progress=progress,
    )

    stop_logits = raw_model.stop_head(raw_model.stop_actn(raw_model.stop_proj(lm_hidden)))
    stop_losses = raw_model.stop_loss(stop_logits.transpose(1, 2), labels)
    denom = torch.clamp(loss_mask.sum(), min=1.0)
    stop_loss = (stop_losses * loss_mask).sum() / denom

    return dit_hidden_3d, loss_mask, diff_loss, stop_loss


def compute_hidden_distill_loss(
    h_student: torch.Tensor,
    mask_student: torch.Tensor,
    h_teacher: torch.Tensor,
    mask_teacher: torch.Tensor,
    do_distill: List[bool],
) -> torch.Tensor:
    losses = []
    B = h_student.shape[0]
    for i in range(B):
        if not do_distill[i]:
            continue
        hs = h_student[i][mask_student[i] > 0.5].float()
        ht = h_teacher[i][mask_teacher[i] > 0.5].float()
        n = min(hs.shape[0], ht.shape[0])
        if n <= 0:
            continue
        hs = hs[:n]
        ht = ht[:n]
        mse = F.mse_loss(hs, ht)
        cos = 1.0 - F.cosine_similarity(hs, ht, dim=-1).mean()
        losses.append(mse + 2.0 * cos)
    if not losses:
        return h_student.sum() * 0.0
    return torch.stack(losses).mean()


def save_lora_checkpoint(model: VoxCPM2Model, lora_cfg: LoRAConfig, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_state = {
        k: v.detach().to("cpu", dtype=torch.bfloat16)
        for k, v in model.get_lora_state_dict().items()
    }
    save_file(lora_state, str(out_dir / "lora_weights.safetensors"))
    cfg_payload = {"lora_config": lora_cfg.model_dump()}
    (out_dir / "lora_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    logger.info(f"Saved VoxCPM2 v5 LM-Only LoRA checkpoint ({len(lora_state)} tensors) -> {out_dir}")


@torch.inference_mode()
def generate_and_autoeval_showcase(
    base_local_dir: str,
    lora_dir: Path,
    lora_cfg: LoRAConfig,
    out_dir: Path,
) -> dict:
    """Single-shot (best-of-1, ZERO translator!) showcase generation + VoiceAutoEvaluator audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = VoxCPM.from_pretrained(
        base_local_dir,
        load_denoiser=False,
        optimize=False,
        lora_config=lora_cfg,
        lora_weights_path=str(lora_dir / "lora_weights.safetensors"),
    )
    sr = tts.tts_model.sample_rate
    saved = []
    for fname, instruct, text, exp in SHOWCASE_TESTS_TH:
        try:
            wav = tts.generate(
                text=f"({instruct}){text}",
                cfg_value=2.0,
                inference_timesteps=10,
            )
            p = out_dir / fname
            sf.write(str(p), wav, sr)
            saved.append((fname, p, text, exp))
        except Exception as e:
            logger.warning(f"Showcase {fname} failed: {e}")

    del tts
    torch.cuda.empty_cache()

    evaluator = VoiceAutoEvaluator(device="cuda:0", load_utmos=True, load_whisper=True)
    report = []
    class_hits, whisp_hits, cers, moss = 0, 0, [], []
    for fname, p, text, exp in saved:
        res = evaluator.evaluate_wav(p, ref_text=text)
        res["expected"] = exp
        exp_cls = exp["exp_class"]
        c_ok = (res["pred_class"] in exp_cls) if isinstance(exp_cls, (list, tuple)) else (res["pred_class"] == exp_cls)
        w_ok = (res["is_whisper"] == exp["exp_whisper"])
        res["class_match"] = c_ok
        res["whisper_match"] = w_ok
        class_hits += int(c_ok)
        whisp_hits += int(w_ok)
        if res["cer"] is not None:
            cers.append(res["cer"])
        if res["utmos"] is not None:
            moss.append(res["utmos"])
        report.append(res)
        logger.info(
            f"  [AutoEval-TH] {fname:24s} | cls={res['pred_class']:6s}({'OK' if c_ok else 'MISS'}) "
            f"| age={res['pred_age_years']:4.1f}y | F0={res['f0_median_hz']:5.1f}Hz "
            f"| whisp={str(res['is_whisper']):5s}({'OK' if w_ok else 'MISS'}) "
            f"| UTMOS={res['utmos']:.2f} | CER={res['cer']:.3f}"
        )

    del evaluator
    torch.cuda.empty_cache()

    summary = {
        "class_acc": round(class_hits / max(len(saved), 1), 3),
        "whisper_acc": round(whisp_hits / max(len(saved), 1), 3),
        "mean_utmos": round(sum(moss) / max(len(moss), 1), 3),
        "mean_cer": round(sum(cers) / max(len(cers), 1), 4),
        "samples": report,
    }
    (out_dir / "autoeval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        f"  [AutoEval-TH Summary] class_acc={summary['class_acc']*100:.0f}% ({class_hits}/{len(saved)}) | "
        f"whisp_acc={summary['whisper_acc']*100:.0f}% | UTMOS={summary['mean_utmos']:.2f} | CER={summary['mean_cer']:.3f}"
    )
    return summary


@torch.inference_mode()
def evaluate_val(model, val_loader, batch_proc: BatchProcessor, accelerator: Accelerator) -> tuple[float, float]:
    raw_model = accelerator.unwrap_model(model)
    raw_model.eval()
    distill_l, diff_l = [], []
    for batch in val_loader:
        packed_t = batch_proc(batch["teacher"])
        packed_s = batch_proc(batch["student"])
        set_all_lora_enabled(raw_model, False)
        ht, mt, _, _ = extract_dit_hidden_and_losses(raw_model, packed_t, 1.0, compute_losses=False)
        set_all_lora_enabled(raw_model, True)
        hs, ms, dl, sl = extract_dit_hidden_and_losses(raw_model, packed_s, 1.0, compute_losses=True)
        kd = compute_hidden_distill_loss(hs, ms, ht, mt, batch["do_distill"])
        distill_l.append(accelerator.gather(kd.detach()).mean().item())
        diff_l.append(accelerator.gather((dl + sl).detach()).mean().item())
    raw_model.train()
    n = max(len(distill_l), 1)
    return sum(distill_l) / n, sum(diff_l) / n


def main():
    parser = argparse.ArgumentParser(description="VoxCPM2 Thai Voice-Design v5 Hidden-State Distillation + LM-Only LoRA")
    parser.add_argument("--init-model", type=str, default="openbmb/VoxCPM2")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-epochs", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--distill-weight", type=float, default=2.5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="bf16",
    )

    base_local_dir = snapshot_download(args.init_model)
    lm_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoRAConfig(
        enable_lm=True,
        enable_dit=False,
        enable_proj=False,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=0.05,
        target_modules_lm=lm_targets,
        target_modules_dit=[],
    )

    if accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("=" * 72)
        logger.info("Starting VoxCPM2 Thai Voice-Design v5 (Direct Hidden-State Distillation + Frozen-DiT LM-Only LoRA)")
        logger.info(f"  Init Model     : {args.init_model}")
        logger.info(f"  LoRA           : LM-ONLY r={args.lora_r}, alpha={args.lora_alpha} (DiT & Proj FROZEN)")
        logger.info(f"  Distill Weight : {args.distill_weight} (MSE + 2*Cosine on dit_hidden)")
        logger.info(f"  Processes      : {accelerator.num_processes} | batch={args.batch_size} | accum={args.grad_accum}")
        logger.info(f"  LR / Epochs    : lr={args.lr} | epochs={args.num_epochs}")
        logger.info("=" * 72)

    model = VoxCPM2Model.from_local(
        base_local_dir,
        optimize=False,
        training=True,
        device=str(accelerator.device),
        lora_config=lora_cfg,
    )
    for name, mod in model.named_children():
        if name != "audio_vae":
            mod.to(device=accelerator.device, dtype=torch.bfloat16)
        else:
            mod.to(device=accelerator.device, dtype=torch.float32)

    batch_proc = BatchProcessor(
        config=model.config,
        audio_vae=model.audio_vae,
        dataset_cnt=1,
        device=accelerator.device,
    )
    batch_proc.text_tokenizer = model.text_tokenizer

    for name, param in model.named_parameters():
        param.requires_grad = ("lora_" in name)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    train_ds = PairedDistillDataset(
        args.train_jsonl, tokenizer=model.text_tokenizer, sample_rate=model.audio_vae.sample_rate, is_train=True
    )
    val_ds = PairedDistillDataset(
        args.val_jsonl, tokenizer=model.text_tokenizer, sample_rate=model.audio_vae.sample_rate, is_train=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=paired_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=paired_collate_fn,
    )

    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / (args.grad_accum * accelerator.num_processes))
    total_steps = max(1, steps_per_epoch * args.num_epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )
    raw_model = accelerator.unwrap_model(model)

    if accelerator.is_main_process:
        n_train = sum(p.numel() for p in trainable_params) / 1e6
        n_total = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(
            f"Trainable LM-Only LoRA params: {n_train:.1f}M / {n_total:.1f}M ({100*n_train/n_total:.2f}%) | "
            f"Train: {len(train_ds)} | Val: {len(val_ds)} | Total opt steps: {total_steps}"
        )

    best_score = -1e9
    global_step = 0
    t_start = time.time()

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        ep_kd_sum = 0.0
        ep_diff_sum = 0.0
        ep_batches = 0
        t_ep = time.time()

        for step, batch in enumerate(train_loader, start=1):
            with accelerator.accumulate(model):
                packed_t = batch_proc(batch["teacher"])
                packed_s = batch_proc(batch["student"])
                progress = float(global_step) / float(max(1, total_steps))

                # 1. Frozen Base VoxCPM2 teacher pass (English prompt) -> exact target dit_hidden
                with torch.no_grad():
                    set_all_lora_enabled(raw_model, False)
                    ht, mt, _, _ = extract_dit_hidden_and_losses(raw_model, packed_t, progress, compute_losses=False)

                # 2. Student pass (Native Thai prompt, LM-Only LoRA enabled)
                set_all_lora_enabled(raw_model, True)
                hs, ms, d_loss, s_loss = extract_dit_hidden_and_losses(raw_model, packed_s, progress, compute_losses=True)
                kd_loss = compute_hidden_distill_loss(hs, ms, ht, mt, batch["do_distill"])

                loss = d_loss + s_loss + args.distill_weight * kd_loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

            kd_v = kd_loss.detach().item()
            df_v = (d_loss + s_loss).detach().item()
            ep_kd_sum += kd_v
            ep_diff_sum += df_v
            ep_batches += 1

            if accelerator.is_main_process and (step % args.log_every == 0 or step == len(train_loader)):
                lr_now = scheduler.get_last_lr()[0]
                elapsed = time.time() - t_start
                logger.info(
                    f"Epoch {epoch}/{args.num_epochs} | Batch {step}/{len(train_loader)} | "
                    f"Step {global_step}/{total_steps} | kd={kd_v:.4f} | diff+stop={df_v:.4f} | "
                    f"lr={lr_now:.2e} | elapsed={elapsed/60:.1f}m"
                )

        val_kd, val_diff = evaluate_val(model, val_loader, batch_proc, accelerator)
        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            logger.info(
                f"=== Epoch {epoch} Complete ({time.time()-t_ep:.1f}s) | "
                f"train_kd={ep_kd_sum/max(ep_batches,1):.4f} | val_kd={val_kd:.4f} | val_diff+stop={val_diff:.4f} ==="
            )

            ep_dir = args.output_dir / f"checkpoint-epoch-{epoch}"
            save_lora_checkpoint(raw_model, lora_cfg, ep_dir)

            summary = generate_and_autoeval_showcase(
                base_local_dir, ep_dir, lora_cfg, args.output_dir / "showcase" / f"epoch_{epoch}"
            )
            composite = 3.0 * summary["class_acc"] + 1.0 * summary["whisper_acc"] + 0.3 * summary["mean_utmos"] - 2.0 * summary["mean_cer"]
            if composite > best_score:
                best_score = composite
                best_dir = args.output_dir / "best"
                save_lora_checkpoint(raw_model, lora_cfg, best_dir)
                logger.info(f"New best Native-Thai v5 AutoEval composite={best_score:.3f} -> {best_dir}")

        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        logger.info(f"VoxCPM2 v5 Hidden-State Distillation finished! Best AutoEval score={best_score:.3f} | Checkpoints in {args.output_dir}")


if __name__ == "__main__":
    main()
