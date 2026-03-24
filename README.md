# Skin Disease Classifier API

FastAPI сервіс для класифікації шкірних захворювань на основі **EfficientNetB2**.

## Класи (9 штук)

| # | Клас | Опис |
|---|------|------|
| 0 | Acne | Акне та розацеа |
| 1 | Eczema | Екзема та атопічний дерматит |
| 2 | Psoriasis | Псоріаз та ліхен |
| 3 | Fungal_Infection | Грибкові інфекції |
| 4 | Viral_Infection | Вірусні інфекції |
| 5 | Bacterial_Infection | Бактеріальні інфекції |
| 6 | Benign_Tumor | Доброякісні пухлини |
| 7 | Malignant_Tumor | Злоякісні пухлини |
| 8 | Pigmentation_Disorder | Порушення пігментації |

## Структура проекту

```
skin-disease-api/
├── main.py                      # FastAPI додаток
├── model_loader.py              # Завантаження моделі та інференс
├── model_config.json            # Конфіг класів
├── skin_disease_model.keras     # Модель (Git LFS)
├── requirements.txt
└── .gitignore
```

## Локальний запуск

```bash
# 1. Встановити залежності
pip install -r requirements.txt

# 2. Запустити сервер
python main.py
# або
uvicorn main:app --reload --port 8000
```

Swagger UI: http://localhost:8000/docs

## API Endpoints

### `GET /health`
Статус сервісу та метадані моделі.

### `POST /predict`
Класифікація зображення.

**Request:** `multipart/form-data` з полем `file` (JPG/PNG/WEBP, до 10MB)

**Response:**
```json
{
  "prediction": "Eczema",
  "confidence": 87.43,
  "top3": [
    {"class_name": "Eczema",  "class_index": 1, "confidence": 87.43},
    {"class_name": "Psoriasis", "class_index": 2, "confidence": 8.21},
    {"class_name": "Acne",    "class_index": 0, "confidence": 2.10}
  ],
  "model": "EfficientNetB2",
  "val_accuracy": 0.7843,
  "inference_ms": 142.5
}
```

## Деплой на Render

1. Push репо на GitHub (модель через Git LFS)
2. Render → New Web Service → підключити репо
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`