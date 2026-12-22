#!/usr/bin/env bash
set -euo pipefail

mkdir -p data logs

echo "[1/5] Building clean Thai text pool..."
python3 scripts/01_build_text_pool.py

echo "[2/5] Pillar A: Cloning 300 LibriTTS-R (CC-BY-4.0) studio speakers (4 workers across 2 GPUs)..."
CUDA_VISIBLE_DEVICES=0 python3 scripts/02_clone_libritts.py --shard-id 0 --num-shards 4 --target-speakers 300 --clips-per-speaker 20 --device cuda:0 > logs/libritts_s0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=0 python3 scripts/02_clone_libritts.py --shard-id 1 --num-shards 4 --target-speakers 300 --clips-per-speaker 20 --device cuda:0 > logs/libritts_s1.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/02_clone_libritts.py --shard-id 2 --num-shards 4 --target-speakers 300 --clips-per-speaker 20 --device cuda:0 > logs/libritts_s2.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/02_clone_libritts.py --shard-id 3 --num-shards 4 --target-speakers 300 --clips-per-speaker 20 --device cuda:0 > logs/libritts_s3.log 2>&1 &
P3=$!
wait $P0 $P1 $P2 $P3

echo "[3/5] Pillar B: Cloning 100 MIT JP ITA + CC-BY-SA-4.0 JVNV anime speakers (4 workers)..."
CUDA_VISIBLE_DEVICES=0 python3 scripts/03_clone_jp_anime.py --shard-id 0 --num-shards 4 --clips-per-ref 22 --device cuda:0 > logs/jp_anime_s0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=0 python3 scripts/03_clone_jp_anime.py --shard-id 1 --num-shards 4 --clips-per-ref 22 --device cuda:0 > logs/jp_anime_s1.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/03_clone_jp_anime.py --shard-id 2 --num-shards 4 --clips-per-ref 22 --device cuda:0 > logs/jp_anime_s2.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/03_clone_jp_anime.py --shard-id 3 --num-shards 4 --clips-per-ref 22 --device cuda:0 > logs/jp_anime_s3.log 2>&1 &
P3=$!
wait $P0 $P1 $P2 $P3

echo "[4/5] Pillar C: Distilling child, elderly, news, documentary, emotions & anime styles (4 workers)..."
CUDA_VISIBLE_DEVICES=0 python3 scripts/04_distill_styles.py --shard-id 0 --num-shards 4 --device cuda:0 > logs/styles_s0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=0 python3 scripts/04_distill_styles.py --shard-id 1 --num-shards 4 --device cuda:0 > logs/styles_s1.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/04_distill_styles.py --shard-id 2 --num-shards 4 --device cuda:0 > logs/styles_s2.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/04_distill_styles.py --shard-id 3 --num-shards 4 --device cuda:0 > logs/styles_s3.log 2>&1 &
P3=$!
wait $P0 $P1 $P2 $P3

echo "[5/5] Assembling final studio-only dataset + acoustic-grounded Thai/EN prompts..."
python3 scripts/05_assemble_dataset.py
echo "Dataset pipeline complete! Ready in data/"
