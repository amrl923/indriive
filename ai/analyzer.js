const ort = require('onnxruntime-node');
const sharp = require('sharp');
const path = require('path');

class RoadDamageAnalyzer {
    constructor(modelPath) {
        this.modelPath = modelPath || path.join(__dirname, '../ai/models/road_damage_yolov8n.onnx');
        this.session = null;
        this.inputName = null;
        this.labels = ['road', 'cracks', 'pothole'];
        this.confThreshold = 0.25;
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
        // YOLOv8 input size
        const targetSize = 640;
        
        // Load and preprocess image
        const image = sharp(imageBuffer);
        const metadata = await image.metadata();
        
        // Calculate padding to maintain aspect ratio
        const scale = Math.min(targetSize / metadata.width, targetSize / metadata.height);
        const newWidth = Math.round(metadata.width * scale);
        const newHeight = Math.round(metadata.height * scale);
        
        // Resize with padding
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
        
        // Convert to Float32 and normalize (BGR to RGB, divide by 255)
        const floatData = new Float32Array(targetSize * targetSize * 3);
        
        for (let i = 0; i < targetSize * targetSize; i++) {
            floatData[i] = data[i * 3 + 2] / 255.0;  // R
            floatData[i + targetSize * targetSize] = data[i * 3 + 1] / 255.0;  // G
            floatData[i + targetSize * targetSize * 2] = data[i * 3] / 255.0;  // B
        }
        
        // Create tensor [1, 3, 640, 640]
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
        
        // Run inference
        const feeds = { [this.inputName]: tensor };
        const results = await this.session.run(feeds);
        
        // Parse YOLOv8 output
        const output = results[this.session.outputNames[0]];
        const detections = this.parseDetections(output.data, output.dims, originalSize, scale);
        
        // Calculate damage metrics
        return this.calculateDamageMetrics(detections, originalSize);
    }

    parseDetections(outputData, outputDims, originalSize, scale) {
        const detections = [];
        const numClasses = this.labels.length;
        
        // YOLOv8 output format: [batch, 4 + num_classes + num_masks, num_predictions]
        // For segmentation: [batch, 4 + num_classes + 32, 8400] for 640x640
        // For detection: [batch, 4 + num_classes, 8400]
        
        const numPredictions = outputDims[2];  // 8400
        const numChannels = outputDims[1];     // 4 + num_classes + masks
        
        // Check if this is segmentation model (has extra channels for masks)
        const isSegmentation = numChannels > 4 + numClasses;
        const maskChannels = isSegmentation ? numChannels - (4 + numClasses) : 0;
        
        for (let i = 0; i < numPredictions; i++) {
            const baseIdx = i;
            
            // Get box coordinates (center x, center y, width, height)
            const cx = outputData[baseIdx];
            const cy = outputData[numPredictions + baseIdx];
            const w = outputData[2 * numPredictions + baseIdx];
            const h = outputData[3 * numPredictions + baseIdx];
            
            // Get class scores
            let maxScore = 0;
            let classId = -1;
            
            for (let c = 0; c < numClasses; c++) {
                const score = outputData[(4 + c) * numPredictions + baseIdx];
                if (score > maxScore) {
                    maxScore = score;
                    classId = c;
                }
            }
            
            // Apply confidence threshold
            if (maxScore < this.confThreshold) continue;
            
            // Convert to xyxy format and scale back to original image
            const x1 = (cx - w / 2) / scale;
            const y1 = (cy - h / 2) / scale;
            const x2 = (cx + w / 2) / scale;
            const y2 = (cy + h / 2) / scale;
            
            // Clamp to image bounds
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
        
        // Apply NMS
        return this.nms(detections);
    }

    nms(detections) {
        // Sort by confidence
        detections.sort((a, b) => b.confidence - a.confidence);
        
        const keep = [];
        const suppressed = new Set();
        
        for (let i = 0; i < detections.length; i++) {
            if (suppressed.has(i)) continue;
            
            keep.push(detections[i]);
            
            for (let j = i + 1; j < detections.length; j++) {
                if (suppressed.has(j)) continue;
                
                // Only compare same class
                if (detections[i].classId !== detections[j].classId) continue;
                
                const iou = this.calculateIoU(detections[i].bbox, detections[j].bbox);
                
                if (iou > this.iouThreshold) {
                    suppressed.add(j);
                }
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
        
        // Group by class
        const byClass = {};
        let totalDamageArea = 0;
        
        for (const det of detections) {
            const area = det.bbox.width * det.bbox.height;
            totalDamageArea += area;
            
            if (!byClass[det.label]) {
                byClass[det.label] = { count: 0, area: 0, objects: [] };
            }
            
            byClass[det.label].count++;
            byClass[det.label].area += area;
            byClass[det.label].objects.push(det);
        }
        
        // Calculate damage score (0-100)
        // Based on: cracks and potholes area relative to road area
        const roadArea = byClass.road?.area || imageArea;
        const cracksArea = byClass.cracks?.area || 0;
        const potholesArea = byClass.pothole?.area || 0;
        
        // Weight potholes more heavily than cracks
        const weightedDamage = cracksArea * 0.5 + potholesArea * 2.0;
        const damageScore = Math.min(100, Math.round((weightedDamage / roadArea) * 100));
        
        // Determine priority
        let priority, estimatedCost;
        
        if (damageScore >= 70 || potholesArea > roadArea * 0.1) {
            priority = 'Critical';
            estimatedCost = Math.floor(roadArea * 0.8) + Math.floor(Math.random() * 200000);
        } else if (damageScore >= 40 || cracksArea > roadArea * 0.15) {
            priority = 'High';
            estimatedCost = Math.floor(roadArea * 0.5) + Math.floor(Math.random() * 150000);
        } else {
            priority = 'Medium';
            estimatedCost = Math.floor(roadArea * 0.2) + Math.floor(Math.random() * 100000);
        }
        
        return {
            success: true,
            damageScore,
            priority,
            estimatedCost: Math.max(50000, Math.min(1000000, estimatedCost)),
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
