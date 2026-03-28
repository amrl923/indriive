# Road Damage AI Analysis System

## Структура

```
ai/
├── convert_dataset.py    # Конвертация Supervisely → YOLO
├── train.py              # Тренировка YOLOv8n
├── analyzer.js           # ONNX Runtime инференс
├── models/               # ONNX модели
│   └── road_damage_yolov8n.onnx
└── dataset/              # YOLO формат датасета
    ├── images/
    ├── labels/
    └── dataset.yaml
```

## Установка зависимостей

### Python (для тренировки)
```bash
pip install ultralytics opencv-python pillow numpy
```

### Node.js (для инференса)
```bash
npm install onnxruntime-node sharp
```

## Подготовка датасета

1. **Конвертация** (выполняется один раз):
```bash
cd ai
python convert_dataset.py /path/to/ann /path/to/img ./dataset
```

Где:
- `/path/to/ann` — папка с JSON аннотациями Supervisely
- `/path/to/img` — папка с изображениями
- `./dataset` — выходная папка в YOLO формате

2. **Структура датасета должна быть**:
```
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Или используй автоматическое разделение в `train.py`.

## Тренировка модели

```bash
# Полный цикл: тренировка + экспорт + валидация
python train.py all --dataset ./dataset/dataset.yaml --epochs 50

# Только тренировка
python train.py train --dataset ./dataset/dataset.yaml --epochs 100

# Экспорт в ONNX
python train.py export --model ./road_damage_training/yolov8n_road/weights/best.pt

# Валидация
python train.py validate --model ./ai/models/road_damage_yolov8n.onnx
```

## Интеграция с сервером

Модель `analyzer.js` интегрируется в `server.js`. После загрузки модели:

```javascript
const RoadDamageAnalyzer = require('./ai/analyzer');
const analyzer = new RoadDamageAnalyzer('./ai/models/road_damage_yolov8n.onnx');
await analyzer.initialize();

// В эндпоинте /api/analyze:
const result = await analyzer.analyze(req.file.buffer);
```

## Параметры модели

| Параметр | Значение |
|----------|----------|
| Модель | YOLOv8n-seg (nano) |
| Размер входа | 640x640 |
| Классы | road, cracks, pothole |
| Формат экспорта | ONNX opset 12 |
| Confidence threshold | 0.25 |
| IoU threshold | 0.45 |

## Расчет повреждений

- **Damage Score**: Взвешенная сумма площади трещин (×0.5) и ям (×2.0) относительно площади дороги
- **Priority**: Critical (≥70% или ямы >10%), High (≥40% или трещины >15%), Medium (<40%)
- **Cost**: На основе площади дороги с случайным компонентом
