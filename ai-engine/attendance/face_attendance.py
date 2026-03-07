import face_recognition
import cv2
import os
import numpy as np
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
# Load Known Faces
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_DIR = os.path.join(BASE_DIR, "known_faces")

known_encodings = []
known_codes = []

marked_today = set()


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


# Load faces once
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
# Face Recognition Function
# ==============================

def recognize_faces(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb)

    encodings = face_recognition.face_encodings(rgb, locations)

    results = []

    for encoding, location in zip(encodings, locations):

        name = "Unknown"
        student_code = None

        if len(known_encodings) > 0:

            face_distances = face_recognition.face_distance(
                known_encodings,
                encoding
            )

            best_match_index = np.argmin(face_distances)

            if face_distances[best_match_index] < 0.45:

                student_code = known_codes[best_match_index]

                student = students_col.find_one(
                    {"student_code": student_code}
                )

                if student:

                    name = student["student_name"]

                    mark_attendance(student_code)

        top, right, bottom, left = location

        results.append({

            "name": name,
            "student_code": student_code,
            "box": (left, top, right, bottom)

        })

    return results