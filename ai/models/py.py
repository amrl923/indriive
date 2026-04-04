from ultralytics import YOLO

# Загружаем вашу обученную модель
model = YOLO("best.pt")

# Конвертируем в формат ONNX
# format="onnx" — целевой формат
# opset=12 (или выше) — версия набора операций ONNX
path = model.export(format="onnx", opset=12)

print(f"Модель успешно сохранена по пути: {path}")
