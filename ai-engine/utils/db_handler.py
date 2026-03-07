import pymongo
from datetime import datetime
import logging
from typing import Dict, List, Any
import threading

logger = logging.getLogger(__name__)

class MongoDBHandler:
    def __init__(self, uri="mongodb://localhost:27017/", db_name="smart_classroom"):
        self.client = None
        self.db = None
        self.connected = False
        
        try:
            self.client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=5000)
            # Test connection
            self.client.admin.command('ping')
            self.db = self.client[db_name]
            self.connected = True
            logger.info(f"✅ Connected to MongoDB: {uri}")
            
            # Create indexes for better performance
            self.create_indexes()
            
        except Exception as e:
            logger.error(f"❌ MongoDB connection failed: {e}")
            self.connected = False
    
    def create_indexes(self):
        """Create indexes for collections"""
        try:
            # Attendance collection indexes
            self.db.attendance.create_index([("timestamp", pymongo.DESCENDING)])
            self.db.attendance.create_index([("date", pymongo.DESCENDING)])
            
            # Sleep logs indexes
            self.db.sleep_logs.create_index([("timestamp", pymongo.DESCENDING)])
            self.db.sleep_logs.create_index([("student_id", pymongo.ASCENDING)])
            
            # Mobile usage indexes
            self.db.mobile_usage.create_index([("timestamp", pymongo.DESCENDING)])
            self.db.mobile_usage.create_index([("student_id", pymongo.ASCENDING)])
            
            # Student status indexes
            self.db.student_status.create_index([("student_id", pymongo.ASCENDING)], unique=True)
            
            logger.info("✅ Database indexes created")
        except Exception as e:
            logger.error(f"❌ Failed to create indexes: {e}")
    
    def save_attendance(self, attendance_data: Dict[str, Any]):
        """Save attendance record"""
        if not self.connected:
            return False
        
        try:
            record = {
                "timestamp": datetime.now(),
                "date": datetime.now().strftime("%Y-%m-%d"),
                "time": datetime.now().strftime("%H:%M:%S"),
                "students_present": attendance_data.get("students_present", []),
                "total_count": attendance_data.get("count", 0),
                "faces_detected": attendance_data.get("total_faces_detected", 0),
                "details": attendance_data.get("faces", [])
            }
            
            result = self.db.attendance.insert_one(record)
            logger.debug(f"✅ Attendance saved: {result.inserted_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to save attendance: {e}")
            return False
    
    def save_sleep_log(self, student_id: str, duration: int = 30):
        """Save sleep detection log"""
        if not self.connected:
            return False
        
        try:
            record = {
                "student_id": student_id,
                "timestamp": datetime.now(),
                "date": datetime.now().strftime("%Y-%m-%d"),
                "time": datetime.now().strftime("%H:%M:%S"),
                "duration": duration,
                "status": "sleeping"
            }
            
            result = self.db.sleep_logs.insert_one(record)
            logger.debug(f"✅ Sleep log saved for {student_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to save sleep log: {e}")
            return False
    
    def save_mobile_usage(self, student_id: str, confidence: float, bbox: List[int]):
        """Save mobile usage log"""
        if not self.connected:
            return False
        
        try:
            record = {
                "student_id": student_id,
                "timestamp": datetime.now(),
                "date": datetime.now().strftime("%Y-%m-%d"),
                "time": datetime.now().strftime("%H:%M:%S"),
                "confidence": confidence,
                "bbox": bbox,
                "status": "mobile_usage"
            }
            
            result = self.db.mobile_usage.insert_one(record)
            logger.debug(f"✅ Mobile usage saved for {student_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to save mobile usage: {e}")
            return False
    
    def update_student_status(self, student_id: str, status_data: Dict[str, Any]):
        """Update real-time student status"""
        if not self.connected:
            return False
        
        try:
            update_data = {
                "$set": {
                    "student_id": student_id,
                    "last_seen": datetime.now(),
                    "last_seen_date": datetime.now().strftime("%Y-%m-%d"),
                    "last_seen_time": datetime.now().strftime("%H:%M:%S"),
                    **status_data
                },
                "$inc": {
                    "total_attendances": 1
                }
            }
            
            result = self.db.student_status.update_one(
                {"student_id": student_id},
                update_data,
                upsert=True
            )
            
            logger.debug(f"✅ Student status updated for {student_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to update student status: {e}")
            return False
    
    def save_accuracy_metrics(self, metrics: Dict[str, Any]):
        """Save accuracy metrics"""
        if not self.connected:
            return False
        
        try:
            record = {
                "timestamp": datetime.now(),
                "date": datetime.now().strftime("%Y-%m-%d"),
                "time": datetime.now().strftime("%H:%M:%S"),
                **metrics
            }
            
            result = self.db.accuracy_metrics.insert_one(record)
            logger.debug(f"✅ Accuracy metrics saved")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to save accuracy metrics: {e}")
            return False
    
    def get_today_attendance(self):
        """Get today's attendance records"""
        if not self.connected:
            return []
        
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            records = list(self.db.attendance.find(
                {"date": today},
                {"_id": 0}
            ).sort("timestamp", pymongo.DESCENDING))
            
            return records
        except Exception as e:
            logger.error(f"❌ Failed to get attendance: {e}")
            return []
    
    def get_student_history(self, student_id: str, limit: int = 10):
        """Get history for a specific student"""
        if not self.connected:
            return {}
        
        try:
            # Get attendance history
            attendance = list(self.db.attendance.find(
                {"students_present": student_id},
                {"_id": 0, "timestamp": 1, "date": 1, "time": 1}
            ).sort("timestamp", pymongo.DESCENDING).limit(limit))
            
            # Get sleep history
            sleep_logs = list(self.db.sleep_logs.find(
                {"student_id": student_id},
                {"_id": 0}
            ).sort("timestamp", pymongo.DESCENDING).limit(limit))
            
            # Get mobile usage history
            mobile_logs = list(self.db.mobile_usage.find(
                {"student_id": student_id},
                {"_id": 0}
            ).sort("timestamp", pymongo.DESCENDING).limit(limit))
            
            return {
                "student_id": student_id,
                "attendance": attendance,
                "sleep_logs": sleep_logs,
                "mobile_logs": mobile_logs
            }
        except Exception as e:
            logger.error(f"❌ Failed to get student history: {e}")
            return {}

    def get_statistics(self):
        """Get overall statistics"""
        if not self.connected:
            return {}
        
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            
            # Today's stats
            today_attendance = self.db.attendance.count_documents({"date": today})
            today_sleep = self.db.sleep_logs.count_documents({"date": today})
            today_mobile = self.db.mobile_usage.count_documents({"date": today})
            
            # Total unique students
            total_students = self.db.student_status.count_documents({})
            
            # Currently present (last 5 minutes)
            five_mins_ago = datetime.now().timestamp() - 300
            current_present = self.db.student_status.count_documents({
                "last_seen": {"$gt": datetime.fromtimestamp(five_mins_ago)}
            })
            
            return {
                "today": {
                    "attendance": today_attendance,
                    "sleep_detections": today_sleep,
                    "mobile_detections": today_mobile
                },
                "total_students": total_students,
                "currently_present": current_present
            }
        except Exception as e:
            logger.error(f"❌ Failed to get statistics: {e}")
            return {}