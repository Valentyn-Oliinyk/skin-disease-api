from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import time

from model_loader import predict, get_config

# ──────────────────────────────────────────────
# Ініціалізація FastAPI
# ──────────────────────────────────────────────
app = FastAPI(
    title="Skin Disease Classifier API",
    description="EfficientNetB2 — класифікація шкірних захворювань (9 класів)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS — дозволяємо запити з будь-якого джерела
# (обмеж origins у продакшені до свого фронтенду)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Pydantic схеми відповідей
# ──────────────────────────────────────────────
class ClassResult(BaseModel):
    class_name: str
    class_index: int
    confidence: float


class PredictResponse(BaseModel):
    prediction:   str
    confidence:   float
    top3:         list[ClassResult]
    model:        str
    val_accuracy: Optional[float]
    inference_ms: float


class HealthResponse(BaseModel):
    status:      str
    model:       str
    num_classes: int
    classes:     list[str]
    val_accuracy: Optional[float]


# ──────────────────────────────────────────────
# Ендпоінти
# ──────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    """Перевірка що API живий."""
    return {"message": "Skin Disease Classifier API is running", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    """
    Статус сервісу та метадані моделі.
    Використовується Render для health-check.
    """
    config = get_config()
    return HealthResponse(
        status="ok",
        model=config["model_architecture"],
        num_classes=config["num_classes"],
        classes=config["classes"],
        val_accuracy=config.get("val_accuracy")
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict_disease(file: UploadFile = File(...)):
    """
    Класифікація шкірного захворювання за фотографією.

    - **file**: зображення у форматі JPG, PNG, WEBP (до 10MB)

    Повертає:
    - **prediction**: назва найбільш вірогідного захворювання
    - **confidence**: впевненість моделі у відсотках
    - **top3**: топ-3 варіанти з впевненістю
    """
    # Валідація типу файлу
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Непідтримуваний тип файлу: {file.content_type}. "
                   f"Допустимі: {', '.join(allowed_types)}"
        )

    # Читаємо байти
    image_bytes = await file.read()

    # Обмеження розміру — 10MB
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Файл занадто великий. Максимум 10MB."
        )

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Порожній файл.")

    # Інференс
    try:
        start = time.perf_counter()
        result = predict(image_bytes)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Помилка інференсу: {str(e)}"
        )

    # Формуємо відповідь
    top3_formatted = [
        ClassResult(
            class_name=item["class"],
            class_index=item["class_index"],
            confidence=item["confidence"]
        )
        for item in result["top3"]
    ]

    return PredictResponse(
        prediction=result["prediction"],
        confidence=result["confidence"],
        top3=top3_formatted,
        model=result["model"],
        val_accuracy=result["val_accuracy"],
        inference_ms=elapsed_ms
    )


# ──────────────────────────────────────────────
# Локальний запуск
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

# uvicorn main:app --reload