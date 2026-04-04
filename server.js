const express = require('express');
const multer = require('multer');
const cors = require('cors');
const path = require('path');
const fs = require('fs');

// AI Analyzer
const RoadDamageAnalyzer = require('./ai/analyzer');
const analyzer = new RoadDamageAnalyzer();

const app = express();
const PORT = process.env.PORT || 3001;

// Настройка CORS
app.use(cors({
  origin: ['http://localhost:3000', 'http://127.0.0.1:3000'],
  methods: ['GET', 'POST'],
  allowedHeaders: ['Content-Type']
}));

// Инициализация модели при старте
let modelLoaded = false;
analyzer.initialize()
    .then(() => {
        modelLoaded = true;
        console.log('✅ AI модель загружена и готова к работе');
    })
    .catch(err => {
        console.error('⚠️ Не удалось загрузить AI модель:', err.message);
        console.log('📌 Сервер будет работать в режиме заглушки (случайные данные)');
    });
const storage = multer.memoryStorage();
const upload = multer({
  storage: storage,
  limits: {
    fileSize: 10 * 1024 * 1024 // 10MB
  },
  fileFilter: (req, file, cb) => {
    if (file.mimetype.startsWith('image/')) {
      cb(null, true);
    } else {
      cb(new Error('Только изображения разрешены'), false);
    }
  }
});

// Эндпоинт для анализа изображения
app.post('/api/analyze', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'Файл не загружен' });
    }

    // Если модель загружена — используем ИИ, иначе — заглушка
    let result;
    
    if (modelLoaded) {
      // Реальный ИИ анализ
      console.log(`🔍 Анализируем: ${req.file.originalname} (${req.file.size} bytes)`);
      const aiResult = await analyzer.analyze(req.file.buffer);
      result = {
        success: true,
        data: {
          damageScore: aiResult.damageScore,
          priority: aiResult.priority,
          estimatedCost: aiResult.estimatedCost,
          fileName: req.file.originalname,
          fileSize: req.file.size,
          analysisTime: aiResult.analysisTime,
          detections: aiResult.detections  // Дополнительная инфа о найденных объектах
        }
      };
      console.log(`✅ Анализ завершен: ${aiResult.priority}, damageScore=${aiResult.damageScore}`);
    } else {
      // Имитация работы YOLOv8 (2 секунды) — заглушка
      await new Promise(resolve => setTimeout(resolve, 2000));

      // Генерация случайных данных анализа
      const damageScore = Math.floor(Math.random() * 100);
      let priority;
      let estimatedCost;

      if (damageScore >= 80) {
        priority = 'Critical';
        estimatedCost = Math.floor(Math.random() * 500000) + 500000;
      } else if (damageScore >= 60) {
        priority = 'High';
        estimatedCost = Math.floor(Math.random() * 300000) + 200000;
      } else {
        priority = 'Medium';
        estimatedCost = Math.floor(Math.random() * 150000) + 50000;
      }

      result = {
        success: true,
        data: {
          damageScore,
          priority,
          estimatedCost,
          fileName: req.file.originalname,
          fileSize: req.file.size,
          analysisTime: new Date().toISOString(),
          detections: {
            total: 0,
            byClass: {},
            boxes: []
          }
        }
      };
    }

    res.json(result);

  } catch (error) {
    console.error('Ошибка анализа:', error);
    res.status(500).json({ 
      error: 'Внутренняя ошибка сервера',
      message: error.message 
    });
  }
});

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({ status: 'OK', timestamp: new Date().toISOString() });
});

// Обработка ошибок
app.use((error, req, res, next) => {
  if (error instanceof multer.MulterError) {
    if (error.code === 'LIMIT_FILE_SIZE') {
      return res.status(400).json({ error: 'Размер файла слишком большой' });
    }
  }
  res.status(500).json({ error: error.message });
});

app.listen(PORT, () => {
  console.log(`Сервер запущен на порту ${PORT}`);
  console.log(`API доступен по адресу: http://localhost:${PORT}`);
});
