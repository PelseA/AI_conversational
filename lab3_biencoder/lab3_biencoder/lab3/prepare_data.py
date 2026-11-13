"""Этап 1. Данные: скачать FiQA2018 и собрать форматы для обучения/оценки.

Источники (одна и та же разметка BEIR FiQA2018, две упаковки):
  - BeIR/fiqa  -> тексты: конфиги "corpus" (документы) и "queries" (все запросы)
  - mteb/fiqa  -> сплиты train/dev/test с qrels (query-id, corpus-id, score)

Создаёт в data/:
  corpus.jsonl            — полный корпус {_id, text}
  queries_{train,dev,test}.jsonl — {_id, text}
  qrels_{train,dev,test}.tsv     — query-id \t corpus-id \t score
  train_random.jsonl      — обучающие пары со СЛУЧАЙНЫМИ негативами
                            (формат FlagEmbedding: {"query", "pos": [...], "neg": [...]})
  stats.json              — счётчики для отчёта (размеры, доли обрезки по длине)

Hard-негативы добавляет отдельный скрипт mine_hn.py -> train_hard.jsonl.
"""
import json
import random
from collections import defaultdict

from datasets import load_dataset

from lab3.common import DATA_DIR, K_NEG, SEED, QUERY_MAX_LEN, PASSAGE_MAX_LEN


def pick_col(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(f"{what}: не нашёл колонку из {candidates}; есть {columns}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- тексты: полный корпус и все запросы (BeIR/fiqa) ---
    beir = load_dataset("BeIR/fiqa", trust_remote_code=True)
    print("BeIR/fiqa configs:", list(beir.keys()))

    corpus_ds = beir["corpus"]
    cid = pick_col(corpus_ds.column_names, ["_id", "id", "doc-id"], "corpus id")
    ctext = pick_col(corpus_ds.column_names, ["text", "passage", "document"], "corpus text")
    corpus = {str(r[cid]): r[ctext] for r in corpus_ds}
    with open(DATA_DIR / "corpus.jsonl", "w", encoding="utf-8") as f:
        for doc_id, text in corpus.items():
            f.write(json.dumps({"_id": doc_id, "text": text}, ensure_ascii=False) + "\n")
    print(f"corpus: {len(corpus)} docs")

    queries_ds = beir["queries"]
    qidc = pick_col(queries_ds.column_names, ["_id", "id", "query-id"], "query id")
    qtext = pick_col(queries_ds.column_names, ["text", "query"], "query text")
    queries_all = {str(r[qidc]): r[qtext] for r in queries_ds}
    print(f"queries total: {len(queries_all)}")

    # --- сплиты и qrels (mteb/fiqa) ---
    mteb = load_dataset("mteb/fiqa", trust_remote_code=True)
    print("mteb/fiqa splits:", list(mteb.keys()))

    pos_by_query = {}
    for split in ["train", "dev", "test"]:
        sub = mteb[split]
        qc = pick_col(sub.column_names, ["query-id", "qid", "query_id"], f"{split} qid")
        dc = pick_col(sub.column_names, ["corpus-id", "did", "doc_id"], f"{split} did")
        sc = pick_col(sub.column_names, ["score", "rel", "relevance"], f"{split} score")
        qrels = [(str(q), str(d)) for q, d, s in zip(sub[qc], sub[dc], sub[sc]) if s >= 1]

        # запросы этого сплита: те, у кого есть хотя бы один позитив
        split_qids = sorted({q for q, _ in qrels})
        with open(DATA_DIR / f"queries_{split}.jsonl", "w", encoding="utf-8") as f:
            for qid in split_qids:
                assert qid in queries_all, f"запрос {qid} нет в BeIR queries"
                f.write(json.dumps({"_id": qid, "text": queries_all[qid]},
                                   ensure_ascii=False) + "\n")
        with open(DATA_DIR / f"qrels_{split}.tsv", "w", encoding="utf-8") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for qid, did in qrels:
                assert did in corpus, f"документ {did} нет в корпусе"
                f.write(f"{qid}\t{did}\t1\n")

        pos_by_query[split] = defaultdict(list)
        for qid, did in qrels:
            pos_by_query[split][qid].append(did)
        print(f"{split}: {len(split_qids)} queries, {len(qrels)} rel pairs")

    # --- обучающий файл со случайными негативами ---
    rng = random.Random(SEED)
    all_doc_ids = list(corpus.keys())
    train_queries = {}
    with open(DATA_DIR / "queries_train.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            train_queries[obj["_id"]] = obj["text"]

    n_trunc_q, n_trunc_p, n_pos = 0, 0, 0
    lines = []
    for qid, pos_list in pos_by_query["train"].items():
        text_q = train_queries[qid]
        neg_pool = [d for d in all_doc_ids if d not in set(pos_list)]
        negs = rng.sample(neg_pool, K_NEG)
        lines.append(json.dumps({
            "query": text_q,
            "pos": [corpus[d] for d in pos_list],
            "neg": [corpus[d] for d in negs],
        }, ensure_ascii=False))
        n_trunc_q += len(text_q) > 4 * QUERY_MAX_LEN   # грубая оценка: ~4 символа на токен
        n_trunc_p += sum(len(corpus[d]) > 4 * PASSAGE_MAX_LEN for d in pos_list)
        n_pos += len(pos_list)

    with open(DATA_DIR / "train_random.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    stats = {
        "corpus_docs": len(corpus),
        "train_queries": len(pos_by_query["train"]),
        "train_pairs": len(lines),
        "k_neg": K_NEG,
        "truncated_queries_frac": round(n_trunc_q / max(len(lines), 1), 4),
        "truncated_positives_frac": round(n_trunc_p / max(n_pos, 1), 4),
    }
    with open(DATA_DIR / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
