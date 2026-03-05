from datetime import datetime
from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
db = client["smart_classroom"]

sleep_collection = db["sleep_monitoring"]

def save_sleep_status(student_data, status):

    now = datetime.now()

    record = {
        "student_id": student_data["student_id"],
        "name": student_data["name"],
        "roll_no": student_data["roll_no"],
        "register_no": student_data["register_no"],
        "status": status,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S")
    }

    sleep_collection.insert_one(record)
    print(f"[SLEEP STATUS SAVED] {student_data['name']} - {status}")
