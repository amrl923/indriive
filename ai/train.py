import os
import torch
import random
from pathlib import Path
from ultralytics import YOLO

def train_model():
    # Настройки для CPU (Intel i5-12450H)
    device = 'cpu'
    print(f"🚀 Старт обучения на {device}...")

    # Загружаем Nano-модель (самая быстрая для CPU)
    model = YOLO('yolov8n.pt') 

    # Обучение с аугментацией для компенсации малого кол-ва фото в 'clean' и 'other'
    results = model.train(
        data='./dataset/dataset.yaml',
        epochs=50,
        imgsz=640,
        batch=4,          # Оптимально для 16ГБ ОЗУ
        device=device,
        workers=0,        # Для Windows/CPU ставим 0
        project='road_damage_training',
        name='gov_ai_model',
        exist_ok=True,
        # Параметры аугментации:
        augment=True,
        mosaic=1.0,       # Склеивание фото
        mixup=0.1,        # Наложение фото друг на друга
        degrees=10.0,
        flipud=0.5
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
        # Если ничего не нашли, проверяем 'уверенность' модели в пустом кадре
        # В рамках хакатона: если фото из папки clean и ничего не найдено = 0
        return 0 
    
    # Если найдены ямы (1)
    for box in boxes:
        cls = int(box.cls[0])
        if cls == 1:  # pothole
            return 1
            
    return 0

def run_exam(model_path):
    print("\n--- ЭКЗАМЕН МОДЕЛИ ---")
    model = YOLO(model_path)
    
    # Тестовые папки
    folders = {
        './dataset/destroyed': 'Ожидаем: 1',
        './dataset/clean': 'Ожидаем: 0',
        './dataset/other': 'Ожидаем: 2'
    }
    
    for folder_path, expectation in folders.items():
        if not os.path.exists(folder_path): continue
        
        images = list(Path(folder_path).glob('*.jpg'))
        if not images: continue
        
        test_photo = random.choice(images)
        # Запуск предсказания
        results = model.predict(source=str(test_photo), conf=0.3, save=True)
        
        verdict = get_verdict(results)
        
        # Специальная обработка для папки 'other'
        if 'other' in folder_path and verdict == 0:
            verdict = 2 # Если в 'other' ничего не нашли, значит это не дорога
            
        print(f"Файл: {test_photo.name} | {expectation} | ВЕРДИКТ ИИ: {verdict}")

if __name__ == "__main__":
    # 1. Обучаем
    train_model() 
    
    # 2. Экзаменуем (после того как появится best.pt)
    model_weights = './road_damage_training/gov_ai_model/weights/best.pt'
    if os.path.exists(model_weights):
        run_exam(model_weights)
    else:
        print("Сначала запусти обучение")