from ultralytics import YOLO
import mediapipe as mp
import cv2


class MobileDetector:

    def __init__(self):

        print("[INFO] Loading YOLOv8 model...")
        self.model = YOLO("yolov8n.pt")
        print("[INFO] YOLOv8 Loaded Successfully")

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6
        )

        self.CONF_THRESHOLD = 0.7
        self.phone_counter = 0
        self.FRAME_THRESHOLD = 5


    def detect(self, frame):

        phone_boxes = []
        using_phone = False

        # ---------------- YOLO DETECTION ----------------
        results = self.model(frame, verbose=False)

        for r in results:
            for box in r.boxes:

                conf = float(box.conf[0])
                if conf < self.CONF_THRESHOLD:
                    continue

                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]

                if label != "cell phone":
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                width = x2 - x1
                height = y2 - y1

                # ignore tiny objects
                if width < 50 or height < 80:
                    continue

                ratio = height / width
                if ratio < 1.2 or ratio > 2.6:
                    continue

                phone_boxes.append((x1, y1, x2, y2))

        # ---------------- HAND DETECTION ----------------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        hand_boxes = []

        if results.multi_hand_landmarks:

            h, w, _ = frame.shape

            for hand in results.multi_hand_landmarks:

                xs = [lm.x * w for lm in hand.landmark]
                ys = [lm.y * h for lm in hand.landmark]

                hx1, hx2 = int(min(xs)), int(max(xs))
                hy1, hy2 = int(min(ys)), int(max(ys))

                hand_boxes.append((hx1, hy1, hx2, hy2))

        # ---------------- PHONE + HAND OVERLAP ----------------
        overlap_detected = False

        for (px1, py1, px2, py2) in phone_boxes:
            for (hx1, hy1, hx2, hy2) in hand_boxes:

                if px1 < hx2 and px2 > hx1 and py1 < hy2 and py2 > hy1:
                    overlap_detected = True

        # ---------------- FRAME CONFIRMATION ----------------
        if overlap_detected:
            self.phone_counter += 1
        else:
            self.phone_counter = 0

        if self.phone_counter >= self.FRAME_THRESHOLD:
            using_phone = True

        return using_phone, phone_boxes