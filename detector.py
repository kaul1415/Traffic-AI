"""detector.py - wraps YOLOv8 for vehicle detection (Day 1)."""
import cv2
from ultralytics import YOLO

AUTO_AREA_RATIO = 0.04

# COCO class ids -> names (COCO has no ambulance; that comes from our own model later)
VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

COLORS = {"bicycle": (255, 255, 0), "car": (0, 200, 0), "motorcycle": (255, 160, 0),
          "bus": (0, 140, 255), "truck": (0, 0, 255), "auto": (200, 0, 200)}


class TrafficDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.35, imgsz=640):
        self.model = YOLO(model_path)  # downloads yolov8n.pt on first run
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, frame):
        h, w = frame.shape[:2]
        frame_area = h * w
        result = self.model(frame, conf=self.conf, imgsz=self.imgsz,
                            classes=list(VEHICLE_CLASSES), verbose=False)[0]
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            name = VEHICLE_CLASSES[cls_id]
            # heuristic: a "bus" that is small relative to the frame is probably an auto
            if name == "bus" and ((x2 - x1) * (y2 - y1)) / frame_area < AUTO_AREA_RATIO:
                name = "auto"
            detections.append((name, conf, (x1, y1, x2, y2)))
        return detections

    @staticmethod
    def count(detections):
        counts = {}
        for name, _, _ in detections:
            counts[name] = counts.get(name, 0) + 1
        return counts

    @staticmethod
    def draw(frame, detections):
        for name, conf, (x1, y1, x2, y2) in detections:
            color = COLORS.get(name, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{name} {conf:.2f}", (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return frame