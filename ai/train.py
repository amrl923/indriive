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
    Класс 0 = pothole.
    Возвращает True если яма найдена, False если нет.
    """
    boxes = results[0].boxes
    return len(boxes) > 0


def run_exam(model_path):
    print("\n--- ЭКЗАМЕН МОДЕЛИ ---")
    model = YOLO(model_path)

    images_dir = Path('./ai/dataset/images')
    if not images_dir.exists():
        print(f"❌ Папка с изображениями не найдена: {images_dir}")
        return

    images = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    if not images:
        print("❌ Изображения не найдены в папке images")
        return

    # Берём 5 случайных фото для экзамена (или меньше, если фото мало)
    sample = random.sample(images, min(5, len(images)))

    print(f"Тестируем на {len(sample)} случайных фото из {len(images)} доступных:\n")
    for test_photo in sample:
        results = model.predict(source=str(test_photo), conf=0.3, save=True)
        found = get_verdict(results)
        label = "Яма найдена" if found else "Ям нет"
        print(f"Файл: {test_photo.name} | {label} | Детекций: {len(results[0].boxes)}")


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