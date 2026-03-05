import cv2
from datetime import datetime
from pymongo import MongoClient
import pyttsx3

from attendance.face_attendance import recognize_faces
from sleep_detection.sleep_detector import SleepDetector
from mobile_detection.yolo_detector import MobileDetector


client = MongoClient("mongodb://localhost:27017")
db = client["smart_classroom"]

students_col = db["students"]
sleep_col = db["sleep_monitoring"]
mobile_col = db["mobile_usage"]


cap = cv2.VideoCapture(0)

sleep_detector = SleepDetector()
mobile_detector = MobileDetector()


engine = pyttsx3.init(driverName="sapi5")
engine.setProperty("rate",165)
engine.setProperty("volume",1.0)

is_speaking=False

def speak(text):

    global is_speaking

    if not is_speaking:
        try:
            is_speaking=True
            engine.say(text)
            engine.runAndWait()
        except:
            pass
        is_speaking=False


print("[INFO] Smart Classroom Monitoring Started")

student_tracker={}
alert_tracker={}

while True:

    ret,frame = cap.read()

    if not ret:
        break


    faces = recognize_faces(frame)

    mobile_detected,phone_boxes = mobile_detector.detect(frame)


    for (x1,y1,x2,y2) in phone_boxes:
        cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
        cv2.putText(frame,"Phone",(x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)


    for person in faces:

        name = person["name"]
        student_code = person["student_code"]
        left,top,right,bottom = person["box"]

        if not student_code:
            continue


        student = students_col.find_one({"student_code":student_code})

        if not student:
            continue

        roll_no = student["roll_no"]
        register_no = student["register_no"]

        now_time = datetime.now()


        # -----------------------------
        # FACE CROP FOR SLEEP DETECTION
        # -----------------------------

        h,w,_ = frame.shape

        left=max(0,left)
        top=max(0,top)
        right=min(w,right)
        bottom=min(h,bottom)

        face_crop = frame[top:bottom,left:right]

        sleep_status="Awake"

        if face_crop.size != 0:
            sleep_status = sleep_detector.detect(face_crop)


        # -----------------------------
        # MOBILE CHECK
        # -----------------------------

        using_mobile=False

        for (px1,py1,px2,py2) in phone_boxes:

            if left < px2 and right > px1 and top < py2 and bottom > py1:
                using_mobile=True
                break


        if using_mobile:
            final_status="Phone Using"
            color=(255,0,0)

        elif sleep_status=="Drowsy":
            final_status="Drowsy"
            color=(0,0,255)

        else:
            final_status="Awake"
            color=(0,255,0)


        if student_code not in alert_tracker:
            alert_tracker[student_code]={"mobile":False,"drowsy":False}


        if using_mobile and not alert_tracker[student_code]["mobile"]:
            print(f"[VOICE] {name} mobile detected")
            speak(f"{name}, please stop using your mobile phone")
            alert_tracker[student_code]["mobile"]=True


        if sleep_status=="Drowsy" and not alert_tracker[student_code]["drowsy"]:
            print(f"[VOICE] {name} drowsy detected")
            speak(f"{name}, please wake up")
            alert_tracker[student_code]["drowsy"]=True


        if final_status=="Awake":
            alert_tracker[student_code]["mobile"]=False
            alert_tracker[student_code]["drowsy"]=False


        cv2.rectangle(frame,(left,top),(right,bottom),color,2)

        cv2.putText(frame,
                    f"{name} | Roll:{roll_no}",
                    (left,top-35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,color,2)

        cv2.putText(frame,
                    final_status,
                    (left,top-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,color,2)


    cv2.imshow("Smart Classroom AI",frame)

    if cv2.waitKey(1)&0xFF==ord("q"):
        break


cap.release()
cv2.destroyAllWindows()