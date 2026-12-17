# ДЗ 3. LoRA для вызова инструментов

**Антонов Илья**, группа **М05-603**.

**Итоговый адаптер** — LoRA с рангом 16 для Qwen3.5-0.8B. [Скачать архив адаптера](https://github.com/huqamp/llm-hw03/releases/download/v1.0/hw03_lora_r16_adapter.zip)

Точность точного совпадения на dev — **74,0%**. Базовая модель в режиме zero-shot получила **48,3%**. В [отчёте](report.md) приведены результаты всех вариантов и разбор ошибок.

## Подготовка среды

Команды рассчитаны на Linux или Google Colab с GPU. Прогоны выполнялись на Tesla T4 с PyTorch 2.14.1+cu130 из среды Colab.

```bash
python -m pip install -r requirements.txt
mkdir -p data
course=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/mipt_26f/homeworks/hw03_lora_tools
for file in train.jsonl dev.jsonl test_inputs.jsonl; do
  curl -fsSL "$course/data/$file" -o "data/$file"
done
```

[Материалы курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools)

## Обучение и эксперименты

Запуск обучения итогового LoRA-адаптера. Скрипт использует 480 исходных примеров из train, добавляет 120 примеров без подходящего инструмента и сохраняет адаптер в `runs/final/adapter/`.

```bash
python train.py --train data/train.jsonl --output runs/final --method lora --targets all --rank 16 --train-examples 480 --seed 42
```

Для воспроизведения всех трёх вариантов, выбора адаптера по dev и подготовки ответов на тест:

```bash
python run_experiments.py --data data --output runs/comparison --train-examples 480
```

Для базовых замеров на dev откройте [baseline.ipynb](baseline.ipynb) в Colab с T4 и выполните все ячейки. Ноутбук содержит zero-shot и three-shot и использует полный dev.

## Ответы модели

Скачайте архив `hw03_lora_r16_adapter.zip` по ссылке выше в текущую папку и распакуйте его в `adapter/`.

```bash
unzip hw03_lora_r16_adapter.zip -d adapter
```

Затем запустите предсказания:

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output runs/test_answers_base.jsonl
python predict.py --adapter adapter --input data/test_inputs.jsonl --output runs/test_answers.jsonl
python predict.py --adapter adapter --input data/dev.jsonl --output runs/dev_answers.jsonl
python score.py --pred runs/dev_answers.jsonl --ref data/dev.jsonl --errors runs/dev_errors.jsonl
```

Для проверки только что обученного адаптера укажите `--adapter runs/final/adapter`. Генерация жадная, `max_new_tokens=256`. Пустой список `calls` означает отсутствие подходящего инструмента. Если ответ не разбирается, скрипт записывает `"calls": null`.

## Источники

- Данные подготовлены авторами курса на основе Salesforce xLAM Function Calling 60K. Сами наборы скачиваются из репозитория курса. [Датасет Salesforce](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- `score.py` взят из материалов курса. [Лицензия кода курса](LICENSE-course)
- [Карточка базовой модели Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
