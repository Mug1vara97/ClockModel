import os
import argparse
from typing import List, Tuple

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models


# Набор допустимых символов для позиций H1,H2,':',M1,M2
CHARS = list(":0123456789")
CHAR_TO_IDX = {c: i for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {i: c for c, i in CHAR_TO_IDX.items()}


def read_gray(path: str, target_hw: Tuple[int, int] = (64, 128)) -> np.ndarray:
    # Читает изображение и приводит к формату модели.
    # Шаги:
    # - HSV-маска для циан/белых сегментов (подсветка цифр)
    # - CLAHE для выравнивания контраста
    # - Адаптивная бинаризация + морфология для dot-matrix
    # - Ресайз до (64x128), нормализация в [0,1], добавление канал-оси

    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)

    # Цветочувствительная маска: выделяем циановые/белые светящиеся сегменты
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Диапазон циан (при необходимости подстроить)
    cyan_low = np.array([80, 60, 80])
    cyan_high = np.array([105, 255, 255])
    mask_cyan = cv2.inRange(hsv, cyan_low, cyan_high)
    # Диапазон белого (низкая насыщенность, высокая яркость)
    white_low = np.array([0, 0, 200])
    white_high = np.array([179, 60, 255])
    mask_white = cv2.inRange(hsv, white_low, white_high)
    mask_color = cv2.max(mask_cyan, mask_white)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # CLAHE: устойчивость к неравномерному освещению
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    # Адаптивная бинаризация как запасной/дополнительный канал
    mask_adapt = cv2.adaptiveThreshold(
        gray_eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, -5
    )
    # Объединяем маски цвет+адаптивная
    mask = cv2.max(mask_color, mask_adapt)
    # Небольшая морфология для «склейки» точечно-матричных точек
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = gray_eq
    if contours:
        x, y, w, h = cv2.boundingRect(np.vstack(contours))
        pad_x = max(4, w // 20)
        pad_y = max(4, h // 20)
        x = max(0, x - pad_x)
        y = max(0, y - pad_y)
        w = min(gray_eq.shape[1] - x, w + 2 * pad_x)
        h = min(gray_eq.shape[0] - y, h + 2 * pad_y)
        roi = gray_eq[y:y + h, x:x + w]

    img_resized = cv2.resize(roi, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
    img_norm = img_resized.astype("float32") / 255.0
    return img_norm[..., np.newaxis]


def label_from_filename(fname: str) -> str:
    # Извлекает метку времени HH:MM из имени файла.
    # Берутся первые две числовые группы (например, 22_29_aug014 → 22 и 29).
    # Если групп меньше двух — фоллбэк: замена '_' на ':'.

    import re

    base = os.path.basename(fname)
    if base.lower().endswith(".png"):
        base = base[:-4]
    # Извлекаем первые две числовые группы (HH и MM) и формируем HH:MM
    nums = re.findall(r"\d+", base)
    if len(nums) >= 2:
        hh = int(nums[0])
        mm = int(nums[1])
        return f"{hh:02d}:{mm:02d}"
    # Фоллбэк: простая замена '_' на ':'
    base = base.replace("_", ":")
    return base


def load_dataset(data_dir: str) -> Tuple[np.ndarray, List[str]]:
    # Загружает датасет: читает PNG, предобрабатывает и собирает метки HH:MM.

    images: List[np.ndarray] = []
    labels: List[str] = []
    for fname in os.listdir(data_dir):
        if not fname.lower().endswith(".png"):
            continue
        path = os.path.join(data_dir, fname)
        img = read_gray(path)
        lab = label_from_filename(fname)
        # Ожидаем формат HH:MM (ровно 5 символов)
        if len(lab) != 5 or lab[2] != ":":
            continue
        images.append(img)
        labels.append(lab)
    if not images:
        raise RuntimeError("No valid PNG images found in data directory.")
    X = np.stack(images, axis=0)
    return X, labels


def encode_labels(labels: List[str]) -> List[np.ndarray]:
    # Кодирует строковые метки в пять массивов индексов по позициям.

    y = np.array([[CHAR_TO_IDX[c] for c in lab] for lab in labels], dtype=np.int32)
    return [y[:, i] for i in range(5)]


def build_model(input_shape=(64, 128, 1), num_classes: int = len(CHARS)) -> tf.keras.Model:
    # Строит мультиголовую CNN для пяти позиций HH:MM.

    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    # Пять классификационных чисел для позиций 0..4
    outputs = [layers.Dense(num_classes, activation="softmax", name=f"char_{i}")(x) for i in range(5)]
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer="adam",
        loss=["sparse_categorical_crossentropy"] * 5,
        metrics=[["accuracy"]] * 5,
    )
    return model


def train(data_dir: str, epochs: int, batch_size: int, model_out: str) -> None:
    # Обучает модель на PNG из папки `data_synth` и сохраняет на диск.

    X, labels = load_dataset(data_dir)
    y_split = encode_labels(labels)

    model = build_model()
    model.fit(
        X,
        y_split,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=2,
    )
    # Гарантируем валидное расширение файла модели
    if not (model_out.endswith('.keras') or model_out.endswith('.h5')):
        model_out = model_out + '.keras'
    model.save(model_out)


def predict(model_path: str, image_path: str) -> str:
    # Загружает модель и предсказывает строку времени HH:MM для одного изображения.

    model = tf.keras.models.load_model(model_path)
    img = read_gray(image_path)
    pred = model.predict(img[np.newaxis, ...], verbose=0)
    # pred — это список из 5 массивов формы (1, num_classes)
    chars = [IDX_TO_CHAR[int(np.argmax(p[0]))] for p in pred]
    return "".join(chars)


def main() -> None:
    parser = argparse.ArgumentParser(description="HH:MM OCR for 7-seg/dot-matrix clocks")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train model from images in data directory")
    t.add_argument("--data", default="data", help="Folder with PNG images named like 22_59.png")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--out", default="clock_model.keras")

    p = sub.add_parser("predict", help="Predict time from a single image")
    p.add_argument("--model", default="clock_model")
    p.add_argument("--image", required=True)

    args = parser.parse_args()

    if args.cmd == "train":
        train(args.data, args.epochs, args.batch, args.out)
    else:
        result = predict(args.model, args.image)
        print(result)


if __name__ == "__main__":
    main()


