# Лабораторная работа №5
### По курсу «Разговорный AI и большие языковые модели»
#### Тема: Параметрически эффективное дообучение (LoRA) decoder-only LLM для ведения многоходового диалога

**Выполнила:** Пелсе Александра, 506841

---

## 1. Цель работы и выбор модели и датасета
Цель работы — дообучить decoder-only большую языковую модель (LLM) генерировать естественные реплики в многоходовом диалоге с помощью метода **LoRA** и сравнить её качество и стиль ответов с исходной моделью в `zero-shot` режиме.

* **Модель:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co) (~1.5B параметров).
  * *Обоснование выбора:* оптимально укладывается в вычислительный бюджет видеокарты **NVIDIA GeForce GTX 1080 Ti (11 ГБ VRAM)** для дообучения с LoRA в `FP16` без риска переполнения памяти, обладает встроенным шаблоном диалога (`chat_template`) и сильной языковой базой.
* **Датасет:** [`daily_dialog`](https://huggingface.co) (Parquet-версия).
  * *Обоснование выбора:* содержит связные многоходовые бытовые диалоги на английском языке и готовую разбивку на сплиты `train`, `validation` и `test`.

---

## 2. Подготовка данных и протокол обучения
* Из многоходовых диалогов сформированы пары вида **«история из 3 реплик (`user` → `assistant` → `user`) → целевая 4-я реплика (`assistant`)»**:
  * **Обучающая выборка (`train`):** 2 000 диалогов
  * **Валидационная выборка (`validation`):** 200 диалогов
  * **Тестовая выборка (`test`):** 150 диалогов
* **Форматирование и расчёт функции потерь:** использован нативный `chat_template` модели Qwen (`<|im_start|>user ... <|im_end|>`). Токены истории диалога в `labels` замаскированы значением `-100`, чтобы градиенты и `CrossEntropyLoss` считались **строго по токенам целевого ответа ассистента**.

---

## 3. Конфигурация LoRA и затраты ресурсов
* **Оборудование:** NVIDIA GeForce GTX 1080 Ti (11 ГБ VRAM), Ubuntu, `seed = 42`.
* **Гиперпараметры LoRA:**
  * Ранг адаптера `r = 16`, масштабирование `lora_alpha = 32`, `lora_dropout = 0.05`
  * Целевые модули: все линейные проекции внимания и FFN (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
  * Обучаемые параметры: **18 464 768** из **1 562 179 072** (**1.18%** от всех весов модели)
* **Гиперпараметры обучения:** `num_train_epochs = 1`, `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 8` (эффективный батч = `16`), `learning_rate = 2e-4`, `warmup_ratio = 0.1`, `fp16 = True`, `gradient_checkpointing = True`.
* **Фактические затраты:**
  * **Время обучения:** `9.87 мин`
  * **Пиковая занятая видеопамять (VRAM):** `5.74 ГБ`

---

## 4. Сравнение примеров генерации (До и После LoRA)
Генерация выполнялась детерминированно (`do_sample=False`, `max_new_tokens=60`) по единому протоколу.

| Пример | История диалога и эталон | Zero-shot (до обучения) | LoRA `r=16` (после обучения) |
| :--- | :--- | :--- | :--- |
| **1** | **История:** *Hey man , you wanna buy some weed ? / Some what ? / Weed ! You know ? Pot , Ganja , Mary Jane some chronic !*<br>**Эталон:** `Oh , umm , no thanks .` | `I'm sorry, but I can't assist with that.` | `I don't want to hear it . I'm not interested in that kind of stuff .` |
| **2** | **История:** *The taxi drivers are on strike again . / What for ? / They want the government to reduce the price of the gasoline .*<br>**Эталон:** `It is really a hot potato .` | `I'm sorry to hear that the taxi drivers are having trouble with their work due to high gas prices. It's important for governments to consider... If you have any other questions or concerns, feel free to ask!` | `I don't think they will get what they want .` |
| **3** | **История:** *We've managed to reduce our energy consumption... / That's excellent . How have you managed that ? / Mainly because we've invested in a heat recovery system .*<br>**Эталон:** `What does that mean exactly ?` | `That sounds like a smart move! Heat recovery systems can be very effective at reducing energy consumption and costs... Is there anything else I can help with?` | `What is it ?` |
| **4** | **История:** *Believe it or not , tea is the most popular beverage... / Well , people from Asia to Europe all enjoy tea . / Right . And China is the homeland of tea .*<br>**Эталон:** `Yes , Chinese people love drinking tea so much . Some even claim they can't live without tea .` | `Yes, China has a long history of tea cultivation and consumption dating back thousands of years... In fact, China is often referred to as` | `China has been producing and drinking tea for more than 4000 years .` |

---

## 5. Результаты оценки на тестовой выборке (150 диалогов)

| Модель | Режим | BLEU-4 | METEOR |
| :--- | :--- | :---: | :---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | Zero-shot (исходная модель) | 0.35 | 9.09 |
| `Qwen/Qwen2.5-1.5B-Instruct + LoRA (r=16)` | **Fine-tuned (после обучения)** | **2.73** | **16.17** |
| **Прирост (Δ)** | | **+2.38 (×7.8)** | **+7.08 (×1.78)** |

---

## 6. Выводы и ограничения метрик
1. **Смена стиля с ИИ-ассистента на живого собеседника:** Исходная модель `Qwen2.5-1.5B-Instruct` прошла этап согласования (RLHF/DPO), поэтому в `zero-shot` режиме отвечает длинными формальными абзацами, шаблонными отказами и дежурными фразами (*«Is there anything else I can help with?»*). Всего 1 эпоха дообучения с **LoRA (1.18% параметров)** перестроила поведение модели под лаконичный разговорный стиль `daily_dialog` (например, в 3-м примере модель вместо лекции о рекуперации тепла задала естественный уточняющий вопрос *«What is it ?»*, совпавший по смыслу с эталоном *«What does that mean exactly ?»*).
2. **Эффективность LoRA:** Использование низкоранговых адаптеров в сочетании с `gradient_checkpointing` позволило дообучить модель на 1.5B параметров за **9.87 минут**, уложившись в **5.74 ГБ VRAM** (менее половины памяти GTX 1080 Ti).
3. **Рост количественных метрик:** Метрика **BLEU-4** выросла почти в 8 раз (с `0.35` до `2.73`), а **METEOR** — в 1.78 раза (с `9.09` до `16.17`).
4. **Ограничения BLEU-4 и METEOR для диалоговых задач:**
   * **Проблема «один ко многим» (One-to-Many):** В открытом диалоге на одну реплику существует множество логичных и естественных ответов, тогда как в тестовом наборе зафиксирован только один эталон (`reference`). Так, во 2-м примере ответ модели *«I don't think they will get what they want .»* полностью уместен по контексту, но не пересекается по словам с идиомой эталона *«It is really a hot potato .»*, из-за чего получает низкий балл.
   * **Поверхностное сравнение n-грамм:** `BLEU-4` требует точного совпадения цепочек из 4 слов подряд и сильно занижает оценки на коротких бытовых репликах (длиной 3–5 слов). `METEOR` мягче за счёт учёта стемминга и синонимов (WordNet), однако обе метрики оценивают лишь лексическую близость к эталону, а не реальную связность, естественность и уместность реплики в диалоге.
