from pymongo import MongoClient
import sys
import os

def check_database():
    print("=" * 60)
    print("DATABASE CHECK TOOL")
    print("=" * 60)
    
    try:
        # Connect to MongoDB
        client = MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=2000)
        client.server_info()
        print("\n✅ MongoDB connected successfully")
        
        db = client["smart_classroom"]
        
        # List all collections
        collections = db.list_collection_names()
        print(f"\nCollections in database: {collections}")
        
        # Check students collection
        if "students" in collections:
            students_count = db.students.count_documents({})
            print(f"\n📚 Students collection: {students_count} records")
            
            if students_count > 0:
                print("\nSample student records:")
                for student in db.students.find().limit(5):
                    print(f"   - Code: {student.get('student_code')}")
                    print(f"     Name: {student.get('student_name')}")
                    print(f"     Roll: {student.get('roll_no')}")
                    print(f"     Reg: {student.get('register_no')}")
                    print()
            else:
                print("\n⚠️ No students found in database!")
                print("Please add student records to MongoDB")
        else:
            print("\n⚠️ 'students' collection not found!")
            
        # Check attendance collection
        if "attendance" in collections:
            attendance_count = db.attendance.count_documents({})
            print(f"📊 Attendance collection: {attendance_count} records")
        
    except Exception as e:
        print(f"\n❌ MongoDB connection failed: {e}")
        print("\nPlease make sure MongoDB is running on localhost:27017")

if __name__ == "__main__":
    check_database()