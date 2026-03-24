import json
import numpy as np
from pathlib import Path

# Lazy imports — завантажуються один раз при першому запиті
_model = None
_config = None

BASE_DIR = Path(__file__).parent


def get_config() -> dict:
    global _config
    if _config is None:
        config_path = BASE_DIR / "model_config.json"
        with open(config_path, "r", encoding="utf-8") as f:
            _config = json.load(f)
    return _config


def get_model():
    global _model
    if _model is None:
        import tensorflow as tf
        model_path = BASE_DIR / "skin_disease_model.keras"
        _model = tf.keras.models.load_model(str(model_path))
        print(f"[ModelLoader] Модель завантажена: {model_path}")
    return _model


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Перетворює байти зображення у тензор для EfficientNetB2.
    Повертає numpy array форми (1, IMG_SIZE, IMG_SIZE, 3).
    """
    import tensorflow as tf

    config = get_config()
    img_size = config["img_size"]  # 260

    img = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    img = tf.cast(img, tf.float32)
    img = tf.image.resize(img, [img_size, img_size])
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    img = tf.expand_dims(img, axis=0)  # (1, 260, 260, 3)

    return img.numpy()


def predict(image_bytes: bytes) -> dict:
    """
    Основна функція передбачення.
    Повертає словник з top-3 результатами та впевненістю.
    """
    model  = get_model()
    config = get_config()
    classes = config["classes"]

    tensor = preprocess_image(image_bytes)
    probs  = model.predict(tensor, verbose=0)[0]  # (NUM_CLASSES,)

    # Top-3 за ймовірністю
    top3_indices = np.argsort(probs)[::-1][:3]

    top3 = [
        {
            "class": classes[i],
            "class_index": int(i),
            "confidence": round(float(probs[i]) * 100, 2)
        }
        for i in top3_indices
    ]

    return {
        "prediction":  top3[0]["class"],
        "confidence":  top3[0]["confidence"],
        "top3":        top3,
        "model":       config["model_architecture"],
        "val_accuracy": config.get("val_accuracy", None)
    }