"""Полный пайплайн ЛР-1: baseline -> 8 экспериментов -> dev-оценки -> test.

Запуск:
    python -m lab3.run_all            # всё по порядку
    python -m lab3.run_all --skip-train   # только оценки уже обученных моделей

Сетка (слайд 67 лекции): негативы {random, hard} x B {16, 64} x tau {0.01, 0.05}.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from lab3.common import RUNS_DIR


def run(cmd, cwd=None):
    print(f"\n{'=' * 70}\n$ {' '.join(cmd)}\n{'=' * 70}")
    rc = subprocess.call(cmd, cwd=cwd)
    if rc != 0:
        print(f"FAILED (rc={rc}): {' '.join(cmd)}")
        sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--sub_batch", type=int, default=-1,
                    help="chunking для B=64 если не влазит в VRAM")
    args = ap.parse_args()
    py = sys.executable
    root = Path(__file__).resolve().parent.parent

    # --- Этапы 1-3: данные и hard negatives (один раз) ---
    if not (root / "data" / "train_hard.jsonl").exists() or not args.skip_train:
        run([py, "-m", "lab3.prepare_data"], cwd=root)
        run([py, "-m", "lab3.mine_hn"], cwd=root)

    # --- Этап 2: baseline ---
    run([py, "-m", "lab3.evaluate", "--split", "dev",
         "--model", "intfloat/e5-small", "--name", "baseline"], cwd=root)
    run([py, "-m", "lab3.evaluate", "--split", "test",
         "--model", "intfloat/e5-small", "--name", "baseline"], cwd=root)

    # --- Этап 4: сетка 2x2x2 + dev-оценка каждого запуска ---
    for neg in ["random", "hard"]:
        for batch in [16, 64]:
            for temp in [0.01, 0.05]:
                exp = f"exp_{neg}_b{batch}_t{temp:.2f}"
                model_dir = RUNS_DIR / exp / "final_model"
                if not args.skip_train:
                    cmd = [py, "-m", "lab3.run_train", "--neg_mode", neg,
                           "--batch", str(batch), "--temp", str(temp)]
                    if args.sub_batch > 0:
                        cmd += ["--sub_batch", str(args.sub_batch)]
                    run(cmd, cwd=root)
                if not model_dir.exists():
                    print(f"SKIP eval: нет модели {model_dir}")
                    continue
                run([py, "-m", "lab3.evaluate", "--split", "dev",
                     "--model", str(model_dir), "--name", exp], cwd=root)

    # --- Сводная таблица по dev ---
    eval_dir = RUNS_DIR / "eval"
    rows = []
    for p in sorted(eval_dir.glob("*_dev.json")):
        d = json.load(open(p, encoding="utf-8"))
        rows.append({"name": d["name"], "ndcg@10": d["ndcg_at_10"],
                     "mrr@10": d["mrr_at_10"], "recall@10": d["recall_at_10"]})
    rows.sort(key=lambda r: -r["ndcg@10"])
    table = "\n".join(f"{r['name']:35s} nDCG@10={r['ndcg@10']:.4f}  "
                      f"MRR@10={r['mrr@10']:.4f}  Recall@10={r['recall@10']:.4f}"
                      for r in rows)
    print("\n=== ТАБЛИЦА DEV ===\n" + table)
    with open(RUNS_DIR / "summary_dev.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    best = rows[0]["name"]
    print(f"\nЛучший по dev: {best}. Оцениваем на test:")
    model_dir = RUNS_DIR / best / "final_model"
    if model_dir.exists():
        run([py, "-m", "lab3.evaluate", "--split", "test",
             "--model", str(model_dir), "--name", best], cwd=root)
    else:
        print(f"Модель {model_dir} не найдена — пропуск test-оценки")


if __name__ == "__main__":
    main()
