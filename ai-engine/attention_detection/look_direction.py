import cv2
import mediapipe as mp


class LookDetector:

    def __init__(self):

        print("[INFO] Loading MediaPipe Look Detector")

        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # important landmarks
        self.NOSE = 1
        self.LEFT_FACE = 234
        self.RIGHT_FACE = 454


    def detect(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return "Looking Forward"

        face = results.multi_face_landmarks[0]

        h, w, _ = frame.shape

        nose = face.landmark[self.NOSE]
        left = face.landmark[self.LEFT_FACE]
        right = face.landmark[self.RIGHT_FACE]

        nose_x = nose.x * w
        left_x = left.x * w
        right_x = right.x * w

        face_center = (left_x + right_x) / 2

        diff = nose_x - face_center

        if diff > 20:
            return "Looking Right"

        elif diff < -20:
            return "Looking Left"

        else:
            return "Looking Forward"