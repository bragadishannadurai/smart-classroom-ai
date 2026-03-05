import cv2
from sleep_detection.sleep_detector import SleepDetector

print("Sleep Detection Started...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera failed to open")
    exit()

detector = SleepDetector()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame not received")
        break

    status = detector.detect(frame)

    color = (0, 0, 255) if status == "Drowsy" else (0, 255, 0)

    cv2.putText(
        frame,
        f"Status: {status}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Sleep Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()