"""Общие константы пайплайна ЛР-1.

Модель: intfloat/e5-small (mean pooling, L2-нормализация,
префиксы «query: » / «passage: » — как требует лекция).
Данные: FiQA2018 (BEIR fiqa) — общий полный корпус, готовые сплиты запросов.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
EVAL_DIR = ROOT / "eval"
CACHE_DIR = ROOT / "cache"

BASE_MODEL = "intfloat/e5-small"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
QUERY_MAX_LEN = 64
PASSAGE_MAX_LEN = 128

SEED = 42
K_NEG = 7              # явных негативов на запрос (одинаково в обоих режимах)
TOP_K_MINE = 100       # глубина поиска при майнинге hard негативов
TRAIN_GROUP_SIZE = K_NEG + 1  # 1 позитив + K_NEG негативов на запрос

EVAL_K = 10            # глубина метрик (nDCG@10, MRR@10, Recall@10)
LEARNING_RATE = 1e-5
EPOCHS = 1
WARMUP_RATIO = 0.1
