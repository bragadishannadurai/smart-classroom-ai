import cv2
import mediapipe as mp
import numpy as np
from sleep_detection.ear_utils import calculate_ear


class SleepDetector:

    def __init__(self):

        # EAR threshold (adjust if needed)
        self.EAR_THRESHOLD = 0.24

        # MediaPipe FaceMesh
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # Left eye landmarks
        self.LEFT_EYE = [33,160,158,133,153,144]

        # Right eye landmarks
        self.RIGHT_EYE = [362,385,387,263,373,380]


    def detect(self, frame):

        if frame is None or frame.size == 0:
            return "Awake"

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return "Awake"

        face_landmarks = results.multi_face_landmarks[0]

        h,w,_ = frame.shape

        left_eye=[]
        right_eye=[]

        for idx in self.LEFT_EYE:
            x=int(face_landmarks.landmark[idx].x*w)
            y=int(face_landmarks.landmark[idx].y*h)
            left_eye.append((x,y))

        for idx in self.RIGHT_EYE:
            x=int(face_landmarks.landmark[idx].x*w)
            y=int(face_landmarks.landmark[idx].y*h)
            right_eye.append((x,y))

        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)

        avg_ear = (left_ear + right_ear) / 2.0

        # Debug if needed
        # print("EAR:", avg_ear)

        if avg_ear < self.EAR_THRESHOLD:
            return "Drowsy"
        else:
            return "Awake"