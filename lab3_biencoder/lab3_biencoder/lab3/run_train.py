"""Этап 4. Обучение одного эксперимента сетки 2x2x2.

B (число запросов в одном loss) задаётся напрямую как per_device_train_batch_size;
gradient accumulation этот пул НЕ увеличивает (слайд 67 лекции).
Если B не влазит в VRAM — включается sub_batch_size (chunking кодирования,
слайды 46-47), пул сравнений B при этом сохраняется.

Запуск:
    python -m lab3.run_train --neg_mode hard --batch 64 --temp 0.05
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from lab3.common import (BASE_MODEL, CACHE_DIR, DATA_DIR, EPOCHS, LEARNING_RATE,
                         PASSAGE_MAX_LEN, QUERY_MAX_LEN, RUNS_DIR, SEED,
                         TRAIN_GROUP_SIZE, WARMUP_RATIO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg_mode", required=True, choices=["random", "hard"])
    ap.add_argument("--batch", type=int, required=True, choices=[16, 64])
    ap.add_argument("--temp", type=float, required=True, choices=[0.01, 0.05])
    ap.add_argument("--sub_batch", type=int, default=-1,
                    help="chunking кодирования если B не влазит в VRAM (-1 = выключено)")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "нужен CUDA"

    exp_name = f"exp_{args.neg_mode}_b{args.batch}_t{args.temp:.2f}"
    out_dir = RUNS_DIR / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = DATA_DIR / f"train_{args.neg_mode}.jsonl"
    assert train_data.exists(), f"нет {train_data}; сначала prepare_data.py и/или mine_hn.py"

    cmd = [
        sys.executable, "-m", "FlagEmbedding.finetune.embedder.encoder_only.base",
        "--model_name_or_path", BASE_MODEL,
        "--cache_dir", str(CACHE_DIR),
        "--train_data", str(train_data),
        "--query_max_len", str(QUERY_MAX_LEN),
        "--passage_max_len", str(PASSAGE_MAX_LEN),
        "--pad_to_multiple_of", "8",
        "--query_instruction_for_retrieval", "query: ",
        "--passage_instruction_for_retrieval", "passage: ",
        "--sentence_pooling_method", "mean",
        "--normalize_embeddings", "True",
        "--train_group_size", str(TRAIN_GROUP_SIZE),
        "--output_dir", str(out_dir / "final_model"),
        "--learning_rate", str(LEARNING_RATE),
        "--fp16",
        "--num_train_epochs", str(EPOCHS),
        "--per_device_train_batch_size", str(args.batch),
        "--dataloader_drop_last", "True",
        "--logging_steps", "10",
        "--seed", str(SEED),
        "--temperature", str(args.temp),
        "--warmup_ratio", str(WARMUP_RATIO),
    ]
    if args.sub_batch > 0:
        cmd += ["--sub_batch_size", str(args.sub_batch)]

    # фиксируем конфиг для воспроизводимости (часть сдачи)
    cfg = {"experiment": exp_name, "model": BASE_MODEL,
           "neg_mode": args.neg_mode, "batch": args.batch, "temp": args.temp,
           "sub_batch": args.sub_batch, "train_group_size": TRAIN_GROUP_SIZE,
           "lr": LEARNING_RATE, "epochs": EPOCHS, "seed": SEED,
           "query_max_len": QUERY_MAX_LEN, "passage_max_len": PASSAGE_MAX_LEN,
           "pooling": "mean", "normalize": True,
           "prefix_query": "query: ", "prefix_passage": "passage: ",
           "cmd": " ".join(cmd)}
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print("CMD:", " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(Path(__file__).resolve().parent.parent))
    sys.exit(rc)


if __name__ == "__main__":
    main()
