import cv2
import numpy as np
import dlib


class HeadPoseDetector:

    def __init__(self):
        
        print("Loading head pose")

        self.detector = dlib.get_frontal_face_detector()
         
        try:
            self.predictor = dlib.shape_predictor(
            "attention_detection/shape_predictor_68_face_landmarks.dat"
          )
        except Exception as e:
            print("[ERROR] landmark model not found")
            raise e
        
        self.model_points = np.array([
            (0.0, 0.0, 0.0),        # Nose tip
            (0.0, -330.0, -65.0),   # Chin
            (-225.0, 170.0, -135.0),# Left eye corner
            (225.0, 170.0, -135.0), # Right eye corner
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ])

        self.camera_matrix = np.array([
            [640, 0, 320],
            [0, 640, 240],
            [0, 0, 1]
        ], dtype="double")

        self.dist_coeffs = np.zeros((4, 1))


    def detect(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.detector(gray)

        if len(faces) == 0:
            return "Attentive"

        face = faces[0]

        landmarks = self.predictor(gray, face)

        image_points = np.array([
            (landmarks.part(30).x, landmarks.part(30).y), # Nose
            (landmarks.part(8).x, landmarks.part(8).y),   # Chin
            (landmarks.part(36).x, landmarks.part(36).y),
            (landmarks.part(45).x, landmarks.part(45).y),
            (landmarks.part(48).x, landmarks.part(48).y),
            (landmarks.part(54).x, landmarks.part(54).y)
        ], dtype="double")

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs
        )

        rmat, _ = cv2.Rodrigues(rotation_vector)

        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        pitch, yaw, roll = angles


        if yaw > 20:
            return "Looking Right"

        elif yaw < -20:
            return "Looking Left"

        elif pitch > -150:
            return "Head Down"

        else:
            return "Attentive"
    