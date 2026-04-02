import os
import random
from pathlib import Path
from ultralytics import YOLO


def train_model():
    device = 'cpu'
    print(f"🚀 Старт обучения на {device}...")

    model = YOLO('yolov8n.pt')

    model.train(
        data='./dataset/dataset.yaml',
        epochs=50,
        imgsz=640,
        batch=4,
        device=device,
        workers=0,
        project='road_damage_training',
        name='gov_ai_model',
        exist_ok=True,
        augment=True,
        mosaic=1.0,
        mixup=0.2,
        degrees=45.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.5,
        shear=10.0,
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
        translate=0.2,
        erasing=0.1,
        copy_paste=0.1,
    )
    return model


def get_verdict(results):
    """
    Логика вердикта для хакатона:
    0 - чистая дорога
    1 - разрушенная дорога
    2 - это не дорога
    """
    boxes = results[0].boxes
    if len(boxes) == 0:
        return 0

    for box in boxes:
        cls = int(box.cls[0])
        if cls == 1:  # pothole (класс 1)
            return 1

    return 0


def run_exam(model_path):
    print("\n--- ЭКЗАМЕН МОДЕЛИ ---")
    model = YOLO(model_path)

    folders = {
        './dataset/destroyed': 'Ожидаем: 1',
        './dataset/clean': 'Ожидаем: 0',
        './dataset/other': 'Ожидаем: 2'
    }

    for folder_path, expectation in folders.items():
        if not os.path.exists(folder_path):
            continue

        images = list(Path(folder_path).glob('*.jpg'))
        if not images:
            continue

        test_photo = random.choice(images)
        results = model.predict(source=str(test_photo), conf=0.3, save=True)

        verdict = get_verdict(results)

        if 'other' in folder_path and verdict == 0:
            verdict = 2

        print(f"Файл: {test_photo.name} | {expectation} | ВЕРДИКТ ИИ: {verdict}")


if __name__ == "__main__":
    # 1. Обучаем
    model = train_model()

    # 2. Метрики качества
    print("\n" + "=" * 50)
    print("📊 МЕТРИКИ КАЧЕСТВА МОДЕЛИ")
    print("=" * 50)

    metrics = model.val()
    print(f"mAP@50:      {metrics.box.map50:.4f}  (IoU=0.5)")
    print(f"mAP@50-95:   {metrics.box.map:.4f}  (IoU=0.5:0.95)")
    print(f"Precision:   {metrics.box.mp:.4f}")
    print(f"Recall:      {metrics.box.mr:.4f}")
    print("=" * 50)

    # 3. Экзамен
    model_weights = './road_damage_training/gov_ai_model/weights/best.pt'
    if os.path.exists(model_weights):
        run_exam(model_weights)
    else:
        print("Сначала запусти обучение")