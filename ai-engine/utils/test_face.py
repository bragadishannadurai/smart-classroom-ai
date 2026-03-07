import cv2
from attendance.face_attendance import recognize_faces

cap = cv2.VideoCapture(0)

while True:

    ret,frame = cap.read()

    faces = recognize_faces(frame)

    print("Faces:",faces)

    for face in faces:

        left,top,right,bottom = face["box"]

        cv2.rectangle(frame,(left,top),(right,bottom),(0,255,0),2)

    cv2.imshow("Face Test",frame)

    if cv2.waitKey(1)==27:
        break