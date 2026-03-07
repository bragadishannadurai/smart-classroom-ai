import cv2
from datetime import datetime
from pymongo import MongoClient
import pyttsx3

from attendance.face_attendance import recognize_faces
from sleep_detection.sleep_detector import SleepDetector
from mobile_detection.yolo_detector import MobileDetector
from attention_detection.head_pose_detector import HeadPoseDetector
from attention_detection.look_direction import LookDetector
from attendance.face_tracker import FaceTracker
# ==============================
# MongoDB Connection
# ==============================

client = MongoClient("mongodb://localhost:27017")
db = client["smart_classroom"]

students_col = db["students"]
sleep_col = db["sleep_monitoring"]
mobile_col = db["mobile_usage"]

# ==============================
# Camera Setup
# ==============================

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# ==============================
# Detectors
# ==============================

sleep_detector = SleepDetector()
mobile_detector = MobileDetector()
pose_detector = HeadPoseDetector()
look_dectector = LookDetector()
tracker = FaceTracker()

# ==============================
# Voice Engine
# ==============================

engine = pyttsx3.init(driverName="sapi5")
engine.setProperty("rate", 165)
engine.setProperty("volume", 1.0)

is_speaking = False


def speak(text):
    global is_speaking

    if not is_speaking:
        try:
            is_speaking = True
            engine.say(text)
            engine.runAndWait()
        except:
            pass

        is_speaking = False


# ==============================

if not cap.isOpened():
    print("Camera failed to open")
    exit()

print("[INFO] Smart Classroom Monitoring Started")

student_tracker = {}
alert_tracker = {}
phone_counter = {}

# ==============================
# Main Loop
# ==============================

while True:

    try:

        ret, frame = cap.read()

        if not ret:
            print("[WARNING] Camera frame failed")
            continue

        frame = cv2.flip(frame, 1)

        detections = recognize_faces(frame)
        tracked_faces = tracker.update(detections)

        mobile_detected, phone_boxes = mobile_detector.detect(frame)

        # Draw phone boxes
        for (x1, y1, x2, y2) in phone_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, "Phone", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        for object_id, obj in tracked_faces.items():

            person = obj["data"]

            name = person["name"]
            student_code = person.get("student_code")
            left, top, right, bottom = person["box"]

            if not student_code:
                name ="Unknown"
                roll_no = "-"
                final_status = "Unknown"
                continue


            student = students_col.find_one({"student_code": student_code})

            if not student:
                continue

            roll_no = student["roll_no"]
            register_no = student["register_no"]

            now_time = datetime.now()
         
            # ==============================
            # SAFE FACE CROP
            # ==============================

            h, w, _ = frame.shape

            left = max(0, left)
            top = max(0, top)
            right = min(w, right)
            bottom = min(h, bottom)

            if bottom <= top or right <= left:
                continue

            face_crop = frame[top:bottom, left:right]

            sleep_status = "Awake"

            if face_crop.size != 0:
                sleep_status = sleep_detector.detect(face_crop, student_code)

            # ==============================
            # CHECK PHONE INSIDE FACE
            # ==============================

            using_mobile = False
            margin = 120   # important

            for (px1, py1, px2, py2) in phone_boxes:

             cx = (px1 + px2) // 2
             cy = (py1 + py2) // 2

             if (left - margin) < cx < (right + margin) and (top - margin) < cy < (bottom + margin):
                  using_mobile = True
                  break
            look_status = look_dectector.detect(face_crop)
            attention_status = pose_detector.detect(face_crop)    
            

            # ==============================
            # FINAL STATUS
            # ==============================

            if using_mobile:
                final_status = "Phone Using"

            elif sleep_status == "Drowsy":
                final_status = "Drowsy"

            elif attention_status == "Looking Left" or attention_status == "Looking Right":
                final_status = "Looking Away"

            elif attention_status == "Head Down":
                final_status == "Head Down"
            else:
                final_status = "Attentive"

            # ==============================
            # Initialize trackers
            # ==============================

            if student_code not in alert_tracker:
                alert_tracker[student_code] = {
                    "mobile": False,
                    "drowsy": False
                }

            if student_code not in phone_counter:
                phone_counter[student_code] = 0

            # ==============================
            # Phone Stability Check
            # ==============================

            if using_mobile:
                phone_counter[student_code] += 1
            else:
                phone_counter[student_code] = 0

            # ==============================
            # Voice Alerts
            # ==============================

            if phone_counter[student_code] >= 6:

                if not alert_tracker[student_code]["mobile"]:
                    print(f"[VOICE] {name} mobile detected")
                    speak(f"{name}, please stop using your mobile phone")
                    alert_tracker[student_code]["mobile"] = True

            else:
                alert_tracker[student_code]["mobile"] = False

            if sleep_status == "Drowsy":

                if not alert_tracker[student_code]["drowsy"]:
                    print(f"[VOICE] {name} drowsy detected")
                    speak(f"{name}, please wake up")
                    alert_tracker[student_code]["drowsy"] = True

            else:
                alert_tracker[student_code]["drowsy"] = False

            # ==============================
            # SMART LOGGING
            # ==============================

            if student_code not in student_tracker:
                student_tracker[student_code] = {
                    "last_status": None,
                    "last_logged_time": None
                }

            last_status = student_tracker[student_code]["last_status"]
            last_logged_time = student_tracker[student_code]["last_logged_time"]

            should_log = False

            if last_status != final_status:
                should_log = True

            elif last_logged_time and (now_time - last_logged_time).seconds > 10:
                should_log = True

            if should_log:

                record = {
                    "student_code": student_code,
                    "student_name": name,
                    "roll_no": roll_no,
                    "register_no": register_no,
                    "status": final_status,
                    "date": now_time.strftime("%Y-%m-%d"),
                    "time": now_time.strftime("%H:%M:%S")
                }

                sleep_col.insert_one(record)

                if final_status == "Phone Using":
                    mobile_col.insert_one(record)
                    print(f"[MOBILE LOGGED] {name}")

                student_tracker[student_code]["last_status"] = final_status
                student_tracker[student_code]["last_logged_time"] = now_time

                print(f"[STATUS LOGGED] {name} -> {final_status}")

            # ==============================
            # DRAW BOX
            # ==============================

            if final_status == "Phone Using":
                color = (255, 0, 0)

            elif final_status == "Drowsy":
                color = (0, 0, 255)

            elif final_status == "Looking Away":
                color = (0,165,255)

            elif final_status == "Head Down":
                color = (0,255,255)
            else:
                color = (0, 255, 0)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            cv2.putText(frame,
                        f"{name} | Roll: {roll_no}",
                        (left, top - 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2)

            cv2.putText(frame,
                        f"Status: {final_status}",
                        (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2)

        cv2.imshow("Smart Classroom AI", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    except Exception as e:
        print("[ERROR]", e)

cap.release()
cv2.destroyAllWindows()
