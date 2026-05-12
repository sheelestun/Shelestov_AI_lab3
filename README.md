## Задача 3

- Тип задачи: Детекция
- Датасет: HRPlanes Dataset
- Метрика качества: mAP50

Краткое описание задачи
Задача заключается в разработке модели машинного обучения для детекции самолетов из набора данных HRPlanes Dataset. Целью является классификация и локализация самолетов.

## Стркутура директории

Detection/

├── artifacts/

│   └── /val_result

│   └── /test_result

├── data/

│   └── /img

├── scripts/

│   ├── train.py

│   ├── test.py

│   └── val.py

├── src/

│   └── data.py

│   └── utils.py

│   └── model.py

│   └── prepare_data.py


## Подготовка датасета

- Скачать zip-архив по ссылке: [https://zenodo.org/records/14546832]
- Расархировать в папку data.

## Как воспроизвести

Команда обучения:
```
python scripts/train.py
```
Команда валидации:
```
python scripts/val.py
```
Команда тестирования:
```
python scripts/test.py
```
## Development

- Создание и активация виртуального окружения:

```bash
python -m venv .venv
source .venv/bin/activate
```

- Зависимости
```bash
pip install -r requirements.txt
```

## Результаты обучения
> - **Лучший mAP50 на валидации:** 99.1%
> - **Лучший mAP50-95 на валидации:** 84.6%


### Test Results

> - **Лучший mAP50 на валидации:** 99.1%
> - **Лучший mAP50-95 на валидации:** 84.6%

<img width="2250" height="1500" alt="BoxPR_curve" src="https://github.com/user-attachments/assets/88162e15-7bba-41fb-93b6-efcb87fca7bb" />





