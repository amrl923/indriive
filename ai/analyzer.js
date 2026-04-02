const ort = require('onnxruntime-node');
const sharp = require('sharp');
const path = require('path');

class RoadDamageAnalyzer {
    constructor(modelPath) {
        this.modelPath = modelPath || path.join(__dirname, 'models/best.onnx');
        this.session = null;
        this.inputName = null;
        this.labels = ['clean', 'pothole'];  // 2 класса: 0=clean, 1=pothole
        this.confThreshold = 0.05;
        this.iouThreshold = 0.45;
    }

    async initialize() {
        if (this.session) return;
        console.log('Loading ONNX model from:', this.modelPath);
        try {
            this.session = await ort.InferenceSession.create(this.modelPath);
            this.inputName = this.session.inputNames[0];
            console.log('ONNX model loaded successfully');
            console.log('Input name:', this.inputName);
            console.log('Output names:', this.session.outputNames);
        } catch (error) {
            console.error('Failed to load ONNX model:', error);
            throw error;
        }
    }

    async preprocessImage(imageBuffer) {
        const targetSize = 640;
        const image = sharp(imageBuffer);
        const metadata = await image.metadata();
        const scale = Math.min(targetSize / metadata.width, targetSize / metadata.height);
        const newWidth = Math.round(metadata.width * scale);
        const newHeight = Math.round(metadata.height * scale);
        const processed = image
            .resize(newWidth, newHeight, { fit: 'fill' })
            .extend({
                top: 0,
                bottom: targetSize - newHeight,
                left: 0,
                right: targetSize - newWidth,
                background: { r: 114, g: 114, b: 114 }
            })
            .removeAlpha()
            .raw()
            .toBuffer({ resolveWithObject: true });
        const { data, info } = await processed;
        const floatData = new Float32Array(targetSize * targetSize * 3);
        for (let i = 0; i < targetSize * targetSize; i++) {
            floatData[i] = data[i * 3 + 2] / 255.0;
            floatData[i + targetSize * targetSize] = data[i * 3 + 1] / 255.0;
            floatData[i + targetSize * targetSize * 2] = data[i * 3] / 255.0;
        }
        const tensor = new ort.Tensor('float32', floatData, [1, 3, targetSize, targetSize]);
        return {
            tensor,
            originalSize: { width: metadata.width, height: metadata.height },
            scale,
            padding: { x: 0, y: 0, right: targetSize - newWidth, bottom: targetSize - newHeight }
        };
    }

    async analyze(imageBuffer) {
        await this.initialize();
        const { tensor, originalSize, scale, padding } = await this.preprocessImage(imageBuffer);
        const feeds = { [this.inputName]: tensor };
        const results = await this.session.run(feeds);
        const output = results[this.session.outputNames[0]];
        const detections = this.parseDetections(output.data, output.dims, originalSize, scale);
        return this.calculateDamageMetrics(detections, originalSize);
    }

    parseDetections(outputData, outputDims, originalSize, scale) {
        const detections = [];
        const numClasses = this.labels.length;
        const numPredictions = outputDims[2];
        const numChannels = outputDims[1];
        console.log('[DEBUG] Output dims:', outputDims, 'numClasses:', numClasses, 'predictions:', numPredictions);
        for (let i = 0; i < numPredictions; i++) {
            const baseIdx = i;
            const cx = outputData[baseIdx];
            const cy = outputData[numPredictions + baseIdx];
            const w = outputData[2 * numPredictions + baseIdx];
            const h = outputData[3 * numPredictions + baseIdx];
            let maxScore = 0;
            let classId = -1;
            for (let c = 0; c < numClasses; c++) {
                const score = outputData[(4 + c) * numPredictions + baseIdx];
                if (score > maxScore) {
                    maxScore = score;
                    classId = c;
                }
            }
            if (maxScore >= this.confThreshold && classId === 1) {
                console.log(`[DEBUG] Found detection #${i}: class=${classId} (${this.labels[classId]}), score=${maxScore.toFixed(3)}`);
            }
            if (maxScore < this.confThreshold) continue;
            const x1 = (cx - w / 2) / scale;
            const y1 = (cy - h / 2) / scale;
            const x2 = (cx + w / 2) / scale;
            const y2 = (cy + h / 2) / scale;
            const clampedX1 = Math.max(0, Math.min(x1, originalSize.width));
            const clampedY1 = Math.max(0, Math.min(y1, originalSize.height));
            const clampedX2 = Math.max(0, Math.min(x2, originalSize.width));
            const clampedY2 = Math.max(0, Math.min(y2, originalSize.height));
            detections.push({
                classId,
                label: this.labels[classId],
                confidence: maxScore,
                bbox: {
                    x1: clampedX1,
                    y1: clampedY1,
                    x2: clampedX2,
                    y2: clampedY2,
                    width: clampedX2 - clampedX1,
                    height: clampedY2 - clampedY1
                }
            });
        }
        return this.nms(detections);
    }

    nms(detections) {
        detections.sort((a, b) => b.confidence - a.confidence);
        const keep = [];
        const suppressed = new Set();
        for (let i = 0; i < detections.length; i++) {
            if (suppressed.has(i)) continue;
            keep.push(detections[i]);
            for (let j = i + 1; j < detections.length; j++) {
                if (suppressed.has(j)) continue;
                if (detections[i].classId !== detections[j].classId) continue;
                const iou = this.calculateIoU(detections[i].bbox, detections[j].bbox);
                if (iou > this.iouThreshold) suppressed.add(j);
            }
        }
        return keep;
    }

    calculateIoU(box1, box2) {
        const x1 = Math.max(box1.x1, box2.x1);
        const y1 = Math.max(box1.y1, box2.y1);
        const x2 = Math.min(box1.x2, box2.x2);
        const y2 = Math.min(box1.y2, box2.y2);
        const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        const area1 = box1.width * box1.height;
        const area2 = box2.width * box2.height;
        const union = area1 + area2 - intersection;
        return union > 0 ? intersection / union : 0;
    }

    calculateDamageMetrics(detections, imageSize) {
        const imageArea = imageSize.width * imageSize.height;
        const byClass = {};
        for (const det of detections) {
            const area = det.bbox.width * det.bbox.height;
            if (!byClass[det.label]) {
                byClass[det.label] = { count: 0, area: 0, objects: [] };
            }
            byClass[det.label].count++;
            byClass[det.label].area += area;
            byClass[det.label].objects.push(det);
        }

        // Damage score: количество ям * уверенность + площадь
        const potholes = byClass.pothole?.objects || [];
        const potholesArea = byClass.pothole?.area || 0;
        const potholesCount = potholes.length;
        const avgConfidence = potholesCount > 0
            ? potholes.reduce((s, d) => s + d.confidence, 0) / potholesCount
            : 0;

        // Вклад количества (больше ям = хуже), вклад уверенности, вклад площади
        const countScore = Math.min(50, potholesCount * 8);          // до 50 баллов
        const confScore = Math.round(avgConfidence * 30);             // до 30 баллов
        const areaScore = Math.min(20, Math.round((potholesArea / imageArea) * 200)); // до 20 баллов
        const damageScore = Math.min(100, countScore + confScore + areaScore);

        // Priority levels: None / Low / Medium / High / Critical
        let priority;
        if (detections.length === 0) {
            priority = 'None';
        } else if (damageScore >= 70) {
            priority = 'Critical';
        } else if (damageScore >= 40) {
            priority = 'High';
        } else if (damageScore >= 15) {
            priority = 'Medium';
        } else {
            priority = 'Low';
        }

        return {
            success: true,
            damageScore,
            priority,
            detections: {
                total: detections.length,
                byClass,
                boxes: detections.map(d => ({
                    label: d.label,
                    confidence: Math.round(d.confidence * 100) / 100,
                    bbox: d.bbox
                }))
            },
            analysisTime: new Date().toISOString()
        };
    }
}

module.exports = RoadDamageAnalyzer;