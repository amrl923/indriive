'use client';

import { useState, useRef, useEffect } from 'react';
import { Upload, Camera, AlertCircle, CheckCircle, Clock } from 'lucide-react';

interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  width: number;
  height: number;
}

interface Detection {
  label: string;
  confidence: number;
  bbox: BBox;
}

interface AnalysisResult {
  damageScore: number;
  priority: 'None' | 'Low' | 'Medium' | 'High' | 'Critical';
  fileName: string;
  fileSize: number;
  analysisTime: string;
  detections: {
    total: number;
    boxes: Detection[];
  };
}

export default function RoadAnalysisSystem() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedFile(file);
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
      setResult(null);
      setError('');
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError('');
    const formData = new FormData();
    formData.append('image', selectedFile);
    try {
      const response = await fetch('http://localhost:3001/api/analyze', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (data.success) {
        setResult({ ...data.data, fileName: selectedFile.name, fileSize: selectedFile.size });
      } else {
        setError(data.error || 'Ошибка анализа');
      }
    } catch (err) {
      setError('Не удалось подключиться к серверу анализа');
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Рисуем bbox поверх фото когда приходят результаты
  useEffect(() => {
    if (!result || !canvasRef.current || !imgRef.current) return;
    const img = imgRef.current;
    const canvas = canvasRef.current;

    const draw = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      // Масштабируем canvas до отображаемого размера img
      canvas.style.width = img.offsetWidth + 'px';
      canvas.style.height = img.offsetHeight + 'px';

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      for (const det of result.detections.boxes) {
        if (det.confidence < 0.09) continue; // Показываем рамки только при уверенности >= 9%
        const { x1, y1, width, height } = det.bbox;
        const isPothole = det.label === 'pothole';
        const color = isPothole ? '#ef4444' : '#22c55e';

        // Прямоугольник
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, canvas.width / 300);
        ctx.strokeRect(x1, y1, width, height);

        // Полупрозрачная заливка
        ctx.fillStyle = isPothole ? 'rgba(239,68,68,0.15)' : 'rgba(34,197,94,0.15)';
        ctx.fillRect(x1, y1, width, height);

        // Подпись
        const label = `${det.label} ${Math.round(det.confidence * 100)}%`;
        const fontSize = Math.max(12, canvas.width / 50);
        ctx.font = `bold ${fontSize}px sans-serif`;
        const textWidth = ctx.measureText(label).width;
        const padding = 4;
        ctx.fillStyle = color;
        ctx.fillRect(x1, y1 - fontSize - padding * 2, textWidth + padding * 2, fontSize + padding * 2);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, x1 + padding, y1 - padding);
      }
    };

    if (img.complete) {
      draw();
    } else {
      img.onload = draw;
    }
  }, [result]);

  const getPriorityColor = (priority: string) => {
    switch (priority) {
      case 'Critical': return 'bg-red-500';
      case 'High': return 'bg-orange-500';
      case 'Medium': return 'bg-yellow-500';
      case 'Low': return 'bg-blue-400';
      default: return 'bg-green-500';
    }
  };

  const getPriorityBadgeColor = (priority: string) => {
    switch (priority) {
      case 'Critical': return 'bg-red-100 text-red-800 border-red-200';
      case 'High': return 'bg-orange-100 text-orange-800 border-orange-200';
      case 'Medium': return 'bg-yellow-100 text-yellow-800 border-yellow-200';
      case 'Low': return 'bg-blue-100 text-blue-800 border-blue-200';
      default: return 'bg-green-100 text-green-800 border-green-200';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100">
      <div className="container mx-auto px-4 py-8 max-w-6xl">
        {/* Header */}
        <header className="text-center mb-12">
          <div className="flex items-center justify-center mb-4">
            <div className="bg-blue-600 text-white p-3 rounded-lg mr-3">
              <Camera className="w-8 h-8" />
            </div>
            <h1 className="text-4xl font-bold text-slate-800">
              Система мониторинга дорожного полотна
            </h1>
          </div>
          <p className="text-slate-600 text-lg">
            Государственная система оценки приоритета ремонта дорог
          </p>
        </header>

        {/* Main Content */}
        <main className="grid lg:grid-cols-2 gap-8">
          {/* Upload Section */}
          <div className="bg-white rounded-xl shadow-lg p-8">
            <h2 className="text-2xl font-semibold text-slate-800 mb-6">
              Загрузка изображения
            </h2>

            <div
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-slate-300 rounded-lg p-8 text-center cursor-pointer hover:border-blue-500 transition-colors bg-slate-50"
            >
              {previewUrl ? (
                <div className="space-y-4">
                  {/* Фото + canvas с разметкой поверх */}
                  <div className="relative inline-block mx-auto">
                    <img
                      ref={imgRef}
                      src={previewUrl}
                      alt="Загруженное изображение"
                      className="max-h-64 rounded-lg shadow-md block"
                    />
                    <canvas
                      ref={canvasRef}
                      className="absolute top-0 left-0 pointer-events-none rounded-lg"
                    />
                  </div>
                  <p className="text-sm text-slate-600">{selectedFile?.name}</p>
                </div>
              ) : (
                <div className="space-y-4">
                  <Upload className="w-16 h-16 text-slate-400 mx-auto" />
                  <div>
                    <p className="text-lg font-medium text-slate-700">
                      Нажмите для выбора файла
                    </p>
                    <p className="text-sm text-slate-500">
                      или перетащите изображение сюда
                    </p>
                  </div>
                  <p className="text-xs text-slate-400">
                    Поддерживаются форматы: JPG, PNG, GIF (макс. 10MB)
                  </p>
                </div>
              )}
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileSelect}
              className="hidden"
            />

            {selectedFile && (
              <button
                onClick={handleAnalyze}
                disabled={isAnalyzing}
                className="w-full mt-6 bg-blue-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-blue-700 disabled:bg-slate-400 disabled:cursor-not-allowed transition-colors flex items-center justify-center"
              >
                {isAnalyzing ? (
                  <>
                    <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-white mr-2"></div>
                    Анализирую...
                  </>
                ) : (
                  'Анализировать'
                )}
              </button>
            )}

            {error && (
              <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg flex items-center">
                <AlertCircle className="w-5 h-5 text-red-500 mr-2" />
                <span className="text-red-700">{error}</span>
              </div>
            )}
          </div>

          {/* Results Section */}
          <div className="bg-white rounded-xl shadow-lg p-8">
            <h2 className="text-2xl font-semibold text-slate-800 mb-6">
              Результаты анализа
            </h2>

            {isAnalyzing && (
              <div className="text-center py-12">
                <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto mb-4"></div>
                <p className="text-lg text-slate-700 font-medium">
                  Нейросеть YOLOv8 оценивает повреждения...
                </p>
                <p className="text-sm text-slate-500 mt-2">
                  Это может занять несколько секунд
                </p>
              </div>
            )}

            {result && !isAnalyzing && (
              <div className="space-y-6">
                {/* Priority Badge */}
                <div className="flex items-center justify-between">
                  <span className="text-lg font-medium text-slate-700">Приоритет:</span>
                  <span className={`px-4 py-2 rounded-full font-semibold border ${getPriorityBadgeColor(result.priority)}`}>
                    {result.priority}
                  </span>
                </div>

                {/* Damage Score */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-lg font-medium text-slate-700">Степень повреждения:</span>
                    <span className="text-2xl font-bold text-slate-800">{result.damageScore}%</span>
                  </div>
                  <div className="w-full bg-slate-200 rounded-full h-3">
                    <div
                      className={`h-3 rounded-full ${getPriorityColor(result.priority)}`}
                      style={{ width: `${result.damageScore}%` }}
                    ></div>
                  </div>
                </div>

                {/* Detections count */}
                <div className="p-4 bg-slate-50 rounded-lg">
                  <span className="text-slate-600">Найдено объектов: </span>
                  <span className="font-bold text-slate-800">{result.detections.total}</span>
                </div>

                {/* Objects list with confidence */}
                {result.detections.boxes.length > 0 && (
                  <div className="border rounded-lg overflow-hidden">
                    <div className="bg-slate-100 px-4 py-2 border-b">
                      <span className="font-medium text-slate-700">Объекты:</span>
                    </div>
                    <div className="max-h-48 overflow-y-auto">
                      {result.detections.boxes.map((det, idx) => (
                        <div key={idx} className="flex items-center justify-between px-4 py-2 border-b last:border-0 hover:bg-slate-50">
                          <div className="flex items-center">
                            <div className={`w-3 h-3 rounded-full mr-2 ${det.label === 'pothole' ? 'bg-red-500' : 'bg-green-500'}`} />
                            <span className="text-slate-700 capitalize">{det.label}</span>
                          </div>
                          <span className={`font-semibold ${det.confidence >= 0.5 ? 'text-green-600' : det.confidence >= 0.2 ? 'text-yellow-600' : 'text-orange-600'}`}>
                            {Math.round(det.confidence * 100)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Analysis Info */}
                <div className="border-t pt-4 space-y-2">
                  <div className="flex items-center text-sm text-slate-600">
                    <CheckCircle className="w-4 h-4 mr-2 text-green-500" />
                    <span>Анализ завершен успешно</span>
                  </div>
                  <div className="flex items-center text-sm text-slate-600">
                    <Clock className="w-4 h-4 mr-2 text-blue-500" />
                    <span>Время анализа: {new Date(result.analysisTime).toLocaleTimeString('ru-RU')}</span>
                  </div>
                </div>
              </div>
            )}

            {!result && !isAnalyzing && (
              <div className="text-center py-12 text-slate-400">
                <Camera className="w-16 h-16 mx-auto mb-4" />
                <p className="text-lg">
                  Загрузите изображение для начала анализа
                </p>
              </div>
            )}
          </div>
        </main>

        {/* Footer */}
        <footer className="mt-16 text-center text-slate-600 text-sm">
          <p>© 2026 Система мониторинга дорожного полотна • Государственная услуга</p>
        </footer>
      </div>
    </div>
  );
}