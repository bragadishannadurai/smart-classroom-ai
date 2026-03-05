from ultralytics import YOLO
import torch


class MobileDetector:

    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] YOLO running on {device}")

        self.device = device
        self.model = YOLO("yolov8n.pt")
        self.model.to(device)

        # confidence threshold to reduce false detections
        self.conf_threshold = 0.4


    def detect(self, frame):

        results = self.model(frame, verbose=False, device=self.device)

        phone_detected = False
        phone_boxes = []

        for r in results:

            if r.boxes is None:
                continue

            for box in r.boxes:

                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.model.names[cls_id]

                # detect only phones with good confidence
                if label == "cell phone" and conf > self.conf_threshold:

                    phone_detected = True

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    phone_boxes.append((x1, y1, x2, y2))

        return phone_detected, phone_boxes