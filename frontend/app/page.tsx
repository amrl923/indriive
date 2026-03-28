'use client';

import { useState, useRef } from 'react';
import { Upload, Camera, AlertCircle, CheckCircle, Clock, DollarSign } from 'lucide-react';

interface AnalysisResult {
  damageScore: number;
  priority: 'Critical' | 'High' | 'Medium';
  estimatedCost: number;
  fileName: string;
  fileSize: number;
  analysisTime: string;
}

export default function RoadAnalysisSystem() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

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
        setResult(data.data);
      } else {
        setError(data.error || 'Ошибка анализа');
      }
    } catch (err) {
      setError('Не удалось подключиться к серверу анализа');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const getPriorityColor = (priority: string) => {
    switch (priority) {
      case 'Critical': return 'bg-red-500';
      case 'High': return 'bg-orange-500';
      case 'Medium': return 'bg-yellow-500';
      default: return 'bg-gray-500';
    }
  };

  const getPriorityBadgeColor = (priority: string) => {
    switch (priority) {
      case 'Critical': return 'bg-red-100 text-red-800 border-red-200';
      case 'High': return 'bg-orange-100 text-orange-800 border-orange-200';
      case 'Medium': return 'bg-yellow-100 text-yellow-800 border-yellow-200';
      default: return 'bg-gray-100 text-gray-800 border-gray-200';
    }
  };

  const formatCost = (cost: number) => {
    return new Intl.NumberFormat('ru-RU', {
      style: 'currency',
      currency: 'RUB',
      minimumFractionDigits: 0,
    }).format(cost);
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
                  <img
                    src={previewUrl}
                    alt="Загруженное изображение"
                    className="max-h-64 mx-auto rounded-lg shadow-md"
                  />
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
                    Анализировать...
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

                {/* Estimated Cost */}
                <div className="flex items-center justify-between p-4 bg-blue-50 rounded-lg">
                  <div className="flex items-center">
                    <DollarSign className="w-6 h-6 text-blue-600 mr-2" />
                    <span className="text-lg font-medium text-slate-700">Оценочная стоимость:</span>
                  </div>
                  <span className="text-xl font-bold text-blue-600">
                    {formatCost(result.estimatedCost)}
                  </span>
                </div>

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
