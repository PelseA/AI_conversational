"""Этап 3. Hard negatives: майнинг базовой моделью e5-small по полному корпусу.

Для каждого train-запроса: top-100 документов из полного корпуса (без позитивов),
отбираем K_NEG самых сложных -> data/train_hard.jsonl (формат FlagEmbedding).

Запуск:
    python -m lab3.mine_hn
"""
import json
from collections import defaultdict

import numpy as np

from FlagEmbedding import FlagAutoModel

from lab3.common import (BASE_MODEL, CACHE_DIR, DATA_DIR, K_NEG, PASSAGE_MAX_LEN,
                         QUERY_MAX_LEN, TOP_K_MINE)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    doc_ids = [c["_id"] for c in corpus]
    texts = [c["text"] for c in corpus]
    id_to_pos = {d: i for i, d in enumerate(doc_ids)}

    model = FlagAutoModel.from_finetuned(
        BASE_MODEL,
        query_instruction_for_retrieval="query: ",
        passage_instruction_for_retrieval="passage: ",
        use_fp16=True,
        devices=["cuda:0"],
        pooling_method="mean",
        normalize_embeddings=True,
        cache_dir=str(CACHE_DIR),
    )

    print("encoding corpus...")
    corpus_emb = model.encode_corpus(
        texts, batch_size=256, max_length=PASSAGE_MAX_LEN,
        convert_to_numpy=True).astype(np.float32)

    # qrels train: какие документы уже позитивы запроса
    pos_by_query = defaultdict(set)
    with open(DATA_DIR / "qrels_train.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, did, _ = line.strip().split("\t")
            pos_by_query[qid].add(did)

    queries = load_jsonl(DATA_DIR / "queries_train.jsonl")
    out_lines = []
    n_no_hard = 0
    for qi, q in enumerate(queries):
        qemb = model.encode_queries([q["text"]], max_length=QUERY_MAX_LEN,
                                    convert_to_numpy=True)[0].astype(np.float32)
        scores = corpus_emb @ qemb
        order = np.argsort(-scores)[:TOP_K_MINE]
        hard_idx = []
        for idx in order:
            if len(hard_idx) >= K_NEG:
                break
            if doc_ids[idx] in pos_by_query[str(q["_id"])]:
                continue  # известный позитив — ложный негатив, пропускаем
            hard_idx.append(int(idx))
        if len(hard_idx) < K_NEG:
            n_no_hard += 1
            rest = [i for i in range(len(corpus))
                    if i not in set(order.tolist())
                    and doc_ids[i] not in pos_by_query[str(q["_id"])]]
            extra = np.random.RandomState(42 + qi).choice(
                rest, K_NEG - len(hard_idx), replace=False)
            hard_idx = list(hard_idx) + [int(i) for i in extra]

        pos_texts = [texts[id_to_pos[d]] for d in sorted(pos_by_query[str(q["_id"])])
                     if d in id_to_pos]
        neg_texts = [texts[i] for i in hard_idx]
        out_lines.append(json.dumps({
            "query": q["text"],
            "pos": pos_texts,
            "neg": neg_texts,
        }, ensure_ascii=False))

    with open(DATA_DIR / "train_hard.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"done: {len(out_lines)} queries, {n_no_hard} without enough hard candidates")


if __name__ == "__main__":
    main()
