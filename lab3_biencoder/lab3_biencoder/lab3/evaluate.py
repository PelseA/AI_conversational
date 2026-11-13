"""Оценка: точный поиск по полному корпусу + метрики nDCG@10 / MRR@10 / Recall@10.

Единый протокол для baseline и дообученных чекпоинтов (слайд 68 лекции):
один и тот же корпус, те же сплиты, та же глубина k=10.

Запуск:
    python -m lab3.evaluate --split dev --model intfloat/e5-small --name baseline
    python -m lab3.evaluate --split test --model runs/exp_hard_b64_t005/final_model --name exp7_test
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from FlagEmbedding import FlagAutoModel

from lab3.common import (CACHE_DIR, DATA_DIR, EVAL_K, PASSAGE_MAX_LEN, QUERY_MAX_LEN,
                         RUNS_DIR)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def ndcg_at_k(scores_by_rel, k):
    """scores_by_rel: список (score, rel) в порядке выдачи; rel = 1/0."""
    dcg = sum((2 ** rel - 1) / np.log2(i + 2) for i, (_, rel) in enumerate(scores_by_rel[:k]))
    ideal = sorted([r for _, r in scores_by_rel], reverse=True)[:k]
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--model", required=True, help="HF-имя или путь к чекпоинту")
    ap.add_argument("--name", required=True, help="метка эксперимента для eval/results.json")
    args = ap.parse_args()

    # --- данные ---
    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    doc_ids = [c["_id"] for c in corpus]
    texts = [c["text"] for c in corpus]
    queries = load_jsonl(DATA_DIR / f"queries_{args.split}.jsonl")
    qrels = defaultdict(set)
    with open(DATA_DIR / f"qrels_{args.split}.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, did, _ = line.strip().split("\t")
            qrels[qid].add(did)

    # --- модель (те же префиксы/pooling, что при обучении) ---
    model = FlagAutoModel.from_finetuned(
        args.model,
        query_instruction_for_retrieval="query: ",
        passage_instruction_for_retrieval="passage: ",
        use_fp16=True,
        devices=["cuda:0"],
        pooling_method="mean",
        normalize_embeddings=True,
        cache_dir=str(CACHE_DIR),
    )

    print("encoding corpus...")
    corpus_emb = model.encode_corpus(texts, batch_size=256, max_length=PASSAGE_MAX_LEN,
                                     convert_to_numpy=True).astype(np.float32)
    print("encoding queries...")
    query_emb = model.encode_queries([q["text"] for q in queries],
                                     batch_size=256, max_length=QUERY_MAX_LEN,
                                     convert_to_numpy=True).astype(np.float32)

    # --- точный поиск ---
    scores = query_emb @ corpus_emb.T  # (n_queries, n_docs)
    top_idx = np.argsort(-scores, axis=1)[:, :EVAL_K]

    ndcgs, mrrs, recalls = [], [], []
    examples = []
    for qi, q in enumerate(queries):
        qid = str(q["_id"])
        rel = qrels.get(qid, set())
        ranked = [(scores[qi, j], 1 if doc_ids[j] in rel else 0) for j in top_idx[qi]]
        ndcgs.append(ndcg_at_k(ranked, EVAL_K))
        rr = 0.0
        found = 0
        for rank, (_, is_rel) in enumerate(ranked, start=1):
            if is_rel:
                found += 1
                if rr == 0.0:
                    rr = 1.0 / rank
        mrrs.append(rr)
        recalls.append(found / len(rel) if rel else 0.0)
        if len(examples) < 3:
            examples.append({
                "query_id": qid,
                "query": q["text"],
                "top10": [{"doc_id": doc_ids[j], "score": round(float(scores[qi, j]), 4),
                           "relevant": doc_ids[j] in rel} for j in top_idx[qi]],
            })

    result = {
        "name": args.name,
        "split": args.split,
        "model": args.model,
        "k": EVAL_K,
        "n_queries": len(queries),
        "n_docs": len(corpus),
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "recall_at_10": round(float(np.mean(recalls)), 4),
        "examples": examples,
    }
    out_dir = RUNS_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "examples"},
                     ensure_ascii=False, indent=2))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
