import face_recognition
import cv2
import os
from datetime import datetime
from pymongo import MongoClient

# ==============================
# MongoDB Connection
# ==============================

client = MongoClient("mongodb://localhost:27017")
db = client["smart_classroom"]

students_col = db["students"]
attendance_col = db["attendance"]

# ==============================
# Paths
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_DIR = os.path.join(BASE_DIR, "known_faces")

# ==============================
# Globals
# ==============================

known_encodings = []
known_codes = []
marked_today = set()

# 🚀 SPEED OPTIMIZATION
FRAME_SKIP = 2          # detect every N frames (2 = fast, 3 = faster)
RESIZE_SCALE = 0.5      # 0.5 = good balance

frame_count = 0
tracked_results = []

# ==============================
# Load Known Faces
# ==============================

def load_known_faces():
    print("[INFO] Loading known faces...")

    if not os.path.exists(KNOWN_DIR):
        print("[ERROR] known_faces folder not found")
        return

    for file in os.listdir(KNOWN_DIR):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(KNOWN_DIR, file)

            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                student_code = file.split(".")[0]
                known_codes.append(student_code)
                print(f"[LOADED] {student_code}")
            else:
                print(f"[WARNING] No face found in {file}")


# Load once at startup
load_known_faces()

# ==============================
# Attendance Logic
# ==============================

def mark_attendance(student_code):
    today = datetime.now().strftime("%Y-%m-%d")
    unique_key = f"{student_code}_{today}"

    if unique_key in marked_today:
        return

    student = students_col.find_one({"student_code": student_code})

    if student:
        record = {
            "student_code": student_code,
            "student_name": student["student_name"],
            "roll_no": student["roll_no"],
            "register_no": student["register_no"],
            "date": today,
            "time": datetime.now().strftime("%H:%M:%S"),
            "status": "Present"
        }

        attendance_col.insert_one(record)
        marked_today.add(unique_key)

        print(f"[ATTENDANCE SAVED] {student['student_name']}")

# ==============================
# 🚀 TURBO FACE RECOGNITION
# ==============================

def recognize_faces(frame):
    global frame_count, tracked_results

    frame_count += 1

    # 🚀 Frame skipping for speed
    if frame_count % FRAME_SKIP != 0:
        return tracked_results

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 🚀 Resize frame (BIG speed gain)
    small_rgb = cv2.resize(
        rgb,
        (0, 0),
        fx=RESIZE_SCALE,
        fy=RESIZE_SCALE
    )

    # ✅ FAST detector (CPU friendly)
    locations = face_recognition.face_locations(
        small_rgb,
        model="hog"
    )

    encodings = face_recognition.face_encodings(
        small_rgb,
        locations
    )

    results = []

    for encoding, location in zip(encodings, locations):

        name = "Unknown"
        student_code = None

        if known_encodings:
            distances = face_recognition.face_distance(
                known_encodings,
                encoding
            )

            best_match_index = distances.argmin()
            best_distance = distances[best_match_index]

            # 🎯 tolerance (tune if needed)
            if best_distance < 0.42:
                student_code = known_codes[best_match_index]

                student = students_col.find_one(
                    {"student_code": student_code}
                )

                if student:
                    name = student["student_name"]
                    mark_attendance(student_code)

        # 🔥 Scale box back to original size
        top, right, bottom, left = location

        scale_back = int(1 / RESIZE_SCALE)

        top *= scale_back
        right *= scale_back
        bottom *= scale_back
        left *= scale_back

        results.append({
            "name": name,
            "student_code": student_code,
            "box": (left, top, right, bottom)
        })

    tracked_results = results
    return results