import cv2
import mediapipe as mp
from sleep_detection.ear_utils import calculate_ear


class SleepDetector:

    def __init__(self):

        # More sensitive values
        self.EAR_THRESHOLD = 0.28
        self.FRAME_THRESHOLD = 8

        # store closed frames per student
        self.closed_frames = {}

        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.LEFT_EYE = [33,160,158,133,153,144]
        self.RIGHT_EYE = [362,385,387,263,373,380]


    def detect(self, frame, student_code):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return "Awake"

        h, w, _ = frame.shape

        for face_landmarks in results.multi_face_landmarks:

            left_eye = []
            right_eye = []

            for idx in self.LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                left_eye.append((x, y))

            for idx in self.RIGHT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                right_eye.append((x, y))

            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)

            avg_ear = (left_ear + right_ear) / 2.0

            # initialize student
            if student_code not in self.closed_frames:
                self.closed_frames[student_code] = 0

            if avg_ear < self.EAR_THRESHOLD:
                self.closed_frames[student_code] += 1
            else:
                self.closed_frames[student_code] = 0

            if self.closed_frames[student_code] >= self.FRAME_THRESHOLD:
                return "Drowsy"

            return "Awake"