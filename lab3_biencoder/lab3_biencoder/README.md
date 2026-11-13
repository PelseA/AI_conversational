# Лабораторная 1: обучение Bi-Encoder (e5-small + FiQA2018)

Дообучение `intfloat/e5-small` на FiQA2018 (BEIR) с сеткой экспериментов 2×2×2.
Цель: **+1 п.п. nDCG@10 на test** к baseline. Протокол оценки — единый до и после
обучения: точный поиск по полному корпусу, k=10, сплиты train/dev/test запросов.

## Структура

```
lab3/
  common.py        # константы: модель, префиксы, длины, seed, K_NEG
  prepare_data.py  # скачивание FiQA2018, corpus/queries/qrels, train_random.jsonl
  mine_hn.py       # майнинг hard негативов базовой моделью -> train_hard.jsonl
  run_train.py     # один эксперимент (FlagEmbedding encoder_only/base)
  evaluate.py      # точный поиск + nDCG@10 / MRR@10 / Recall@10
  run_all.py       # полный пайплайн: baseline -> 8 запусков -> dev-таблица -> test
data/              # создаётся скриптами (корпус, qrels, обучающие файлы)
runs/              # чекпоинты, конфиги, eval/*.json, summary_dev.json
```
## Артефакты для сдачи

1. Код: lab3/*.py + ab3_biencoder.ipynb
2. Конфиги: runs/*/config.json
3. Seed: 42, версии: requirements.lock
4. Checkpoint: runs/<best>/final_model/
5. Данные: data/ (корпус, qrels, сплиты)
6. Векторы: runs/doc_vectors.npz (doc_id + embeddings)
7. Результаты: runs/eval/*.json, runs/summary_dev.json

## Установка (RTX 1080 Ti, CUDA)

```bash
# если команда "python" не найдена (Ubuntu):
sudo apt install -y python-is-python3

# виртуальное окружение на уровне корня репозитория
cd /home/pelse@ad.speechpro.com/projects/AI_conversational
python -m venv .venv && source .venv/bin/activate

# PyTorch с CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# FlagEmbedding из исходников (pip-колесо падает на сборке flash-attn)
cd /tmp && git clone https://github.com/FlagOpen/FlagEmbedding.git
cd FlagEmbedding
pip install -e . --no-deps
pip install "transformers>=4.44.2" datasets accelerate \
    sentence_transformers peft ir-datasets sentencepiece protobuf deepspeed

# заморозить версии (часть сдачи)
cd ~/projects/AI_conversational/lab3_biencoder
pip freeze > requirements.lock

# проверка
python -c "import torch, FlagEmbedding; print('OK', torch.cuda.is_available())"
# ожидаем: OK True
```

## Запуск

Всё сразу (baseline → данные → mining → 8 экспериментов → dev-таблица → test лучшего):

```bash
python -m lab3.run_all
```

По шагам:

```bash
python -m lab3.prepare_data    # 1. данные (~5 мин, скачивание + подготовка)
python -m lab3.mine_hn         # 3. hard negatives (кодирует корпус 57k docs)
python -m lab3.evaluate --split dev --model intfloat/e5-small --name baseline
python -m lab3.run_train --neg_mode random --batch 16 --temp 0.01   # ... 8 комбинаций
python -m lab3.evaluate --split dev --model runs/exp_.../final_model --name exp_...
python -m lab3.run_all --skip-train   # повторить только оценки
```

Если B=64 не влазит в 11 ГБ VRAM: `--sub_batch 32` (chunking кодирования,
пул сравнений B=64 сохраняется — слайды 46–47 лекции).

## Фиксированные настройки (часть сдачи)

| Параметр | Значение |
|---|---|
| Модель | intfloat/e5-small |
| Pooling / нормализация | mean / L2 |
| Префиксы | «query: » / «passage: » |
| query_max_len / passage_max_len | 64 / 128 |
| lr / epochs / warmup | 1e-5 / 1 / 0.1 |
| seed | 42 |
| Явных негативов на запрос (K_NEG) | 7 (одинаково в обоих режимах) |
| Hard negatives | top-100 из полного корпуса без позитивов |
| fp16 | да (Turing: bf16 недоступен) |

Сетка: негативы {random, hard} × B {16, 64} × τ {0.01, 0.05}.
B = per_device_train_batch_size (число запросов в одном loss);
gradient accumulation пул НЕ увеличивает — не используется.

## Результаты

- `runs/eval/*_dev.json` — таблица 8 запусков + baseline на dev
- `runs/summary_dev.json` — сводка, отсортирована по nDCG@10
- `runs/eval/{best}_test.json` — итоговая оценка победителя на test
- Критерий приёмки: `nDCG@10(test, best) − nDCG@10(test, baseline) ≥ 0.01`

## Что сдавать

Код + конфиги (runs/*/config.json), seed, версии библиотек (requirements.lock),
команды воспроизведения (этот README), checkpoint + токенизатор
(runs/<exp>/final_model), корпус/qrels/сплиты (data/), векторы документов с doc_id
(для следующей лабораторной с Qdrant — генерируются при оценке, можно сохранить
отдельным проходом evaluate.py).
