import cv2
import math
import time
import numpy as np

import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# CONFIGURATION
# =========================================================

YOLO_MODEL = "yolo11n.pt"
PERSON_CONFIDENCE = 0.35

YAW_THRESHOLD = 25.0
PITCH_THRESHOLD = 25.0

EAR_CLOSED_THRESHOLD = 0.17
EAR_OPEN_THRESHOLD = 0.21

DROWSY_SECONDS = 2.0
YAWN_MOUTH_RATIO = 0.65
YAWN_SECONDS = 1.5


# =========================================================
# INITIALIZE MODELS
# =========================================================

print("Loading YOLO model...")
yolo_model = YOLO(YOLO_MODEL)

print("Initializing MediaPipe FaceMesh...")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=20,
    refine_landmarks=True,
    min_detection_confidence=0.5
)


# =========================================================
# HEAD POSE LANDMARKS
# =========================================================

LANDMARKS = {
    "nose": 1,
    "chin": 152,
    "left_eye": 263,
    "right_eye": 33,
    "left_mouth": 291,
    "right_mouth": 61
}

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# =========================================================
# TEMPORAL TRACKING
# =========================================================

eye_closed_start = {}
yawn_start = {}


def reset_classroom_tracking():
    eye_closed_start.clear()
    yawn_start.clear()


# =========================================================
# BASIC HELPERS
# =========================================================

def distance(point1, point2):
    return math.dist(point1, point2)


def get_point(landmarks, index, width, height):
    point = landmarks[index]
    return int(point.x * width), int(point.y * height)


def calculate_ear(landmarks, eye_indices, width, height):
    points = [
        get_point(landmarks, index, width, height)
        for index in eye_indices
    ]

    vertical_1 = distance(points[1], points[5])
    vertical_2 = distance(points[2], points[4])
    horizontal = distance(points[0], points[3])

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def calculate_eye_aspect_ratio(landmarks, width, height):
    left_ear = calculate_ear(landmarks, LEFT_EYE, width, height)
    right_ear = calculate_ear(landmarks, RIGHT_EYE, width, height)
    return (left_ear + right_ear) / 2.0


# =========================================================
# MOUTH OPENING
# =========================================================

def calculate_mouth_ratio(landmarks, width, height):
    upper_lip = get_point(landmarks, 13, width, height)
    lower_lip = get_point(landmarks, 14, width, height)
    left_corner = get_point(landmarks, 78, width, height)
    right_corner = get_point(landmarks, 308, width, height)

    mouth_height = distance(upper_lip, lower_lip)
    mouth_width = distance(left_corner, right_corner)

    if mouth_width == 0:
        return 0.0

    return mouth_height / mouth_width


# =========================================================
# HEAD POSE
# =========================================================

def estimate_head_direction(landmarks, width, height):
    image_points = np.array([
        (landmarks[LANDMARKS["nose"]].x * width,
         landmarks[LANDMARKS["nose"]].y * height),
        (landmarks[LANDMARKS["chin"]].x * width,
         landmarks[LANDMARKS["chin"]].y * height),
        (landmarks[LANDMARKS["left_eye"]].x * width,
         landmarks[LANDMARKS["left_eye"]].y * height),
        (landmarks[LANDMARKS["right_eye"]].x * width,
         landmarks[LANDMARKS["right_eye"]].y * height),
        (landmarks[LANDMARKS["left_mouth"]].x * width,
         landmarks[LANDMARKS["left_mouth"]].y * height),
        (landmarks[LANDMARKS["right_mouth"]].x * width,
         landmarks[LANDMARKS["right_mouth"]].y * height)
    ], dtype=np.float64)

    focal_length = width
    camera_matrix = np.array([
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return "Unknown", 0.0, 0.0, 0.0

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
        pitch, yaw, roll = angles

        if yaw < -YAW_THRESHOLD:
            direction = "Looking Left"
        elif yaw > YAW_THRESHOLD:
            direction = "Looking Right"
        elif pitch < -PITCH_THRESHOLD:
            direction = "Looking Up"
        elif pitch > PITCH_THRESHOLD:
            direction = "Looking Down"
        else:
            direction = "Facing Forward"

        return direction, float(yaw), float(pitch), float(roll)

    except Exception as error:
        print("Head pose error:", error)
        return "Unknown", 0.0, 0.0, 0.0


# =========================================================
# EYE AND DROWSINESS TRACKING
# =========================================================

def update_eye_tracking(person_id, ear):
    now = time.time()

    if ear <= EAR_CLOSED_THRESHOLD:
        if person_id not in eye_closed_start:
            eye_closed_start[person_id] = now

        closed_duration = now - eye_closed_start[person_id]
        eye_status = "Closed"
    else:
        eye_closed_start.pop(person_id, None)
        closed_duration = 0.0

        if ear >= EAR_OPEN_THRESHOLD:
            eye_status = "Open"
        else:
            eye_status = "Partially Closed"

    is_drowsy = closed_duration >= DROWSY_SECONDS
    return eye_status, closed_duration, is_drowsy


# =========================================================
# YAWN TRACKING
# =========================================================

def update_yawn_tracking(person_id, mouth_ratio):
    now = time.time()

    if mouth_ratio >= YAWN_MOUTH_RATIO:
        if person_id not in yawn_start:
            yawn_start[person_id] = now
        duration = now - yawn_start[person_id]
    else:
        yawn_start.pop(person_id, None)
        duration = 0.0

    possible_yawn = duration >= YAWN_SECONDS
    return possible_yawn, duration


# =========================================================
# FACE BOX
# =========================================================

def get_face_box(landmarks, width, height):
    xs = [int(point.x * width) for point in landmarks]
    ys = [int(point.y * height) for point in landmarks]

    x1 = max(0, min(xs))
    y1 = max(0, min(ys))
    x2 = min(width, max(xs))
    y2 = min(height, max(ys))

    return {
        "x": x1,
        "y": y1,
        "width": max(0, x2 - x1),
        "height": max(0, y2 - y1)
    }


# =========================================================
# FACE TO PERSON MATCHING
# =========================================================

def face_center(face_box):
    return (
        face_box["x"] + face_box["width"] / 2,
        face_box["y"] + face_box["height"] / 2
    )


def match_person(face_box, person_boxes):
    center_x, center_y = face_center(face_box)
    matches = []

    for index, box in enumerate(person_boxes):
        x1, y1, x2, y2 = box

        if x1 <= center_x <= x2 and y1 <= center_y <= y2:
            person_height = max(1, y2 - y1)
            matches.append((person_height, index))

    if not matches:
        return None

    matches.sort()
    return matches[0][1]


# =========================================================
# MAIN CLASSROOM FRAME ANALYSIS
# =========================================================

def analyze_classroom_frame(frame):
    if frame is None:
        raise ValueError("Invalid video frame")

    height, width = frame.shape[:2]

    # YOLO person detection
    results = yolo_model.predict(
        source=frame,
        conf=PERSON_CONFIDENCE,
        classes=[0],
        verbose=False
    )

    person_boxes = []

    if results and results[0].boxes is not None:
        for box in results[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            person_boxes.append((
                max(0, x1),
                max(0, y1),
                min(width, x2),
                min(height, y2)
            ))

    total_people = len(person_boxes)

    # MediaPipe face detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mesh_results = face_mesh.process(rgb)

    faces = []

    if mesh_results.multi_face_landmarks:
        for face_index, face_landmarks in enumerate(
            mesh_results.multi_face_landmarks
        ):
            landmarks = face_landmarks.landmark
            face_box = get_face_box(landmarks, width, height)

            person_index = match_person(face_box, person_boxes)
            person_id = (
                f"person_{person_index}"
                if person_index is not None
                else f"face_{face_index}"
            )

            head_direction, yaw, pitch, roll = estimate_head_direction(
                landmarks, width, height
            )

            ear = calculate_eye_aspect_ratio(landmarks, width, height)
            eye_status, eye_closed_duration, is_drowsy = update_eye_tracking(
                person_id, ear
            )

            mouth_ratio = calculate_mouth_ratio(landmarks, width, height)
            possible_yawn, yawn_duration = update_yawn_tracking(
                person_id, mouth_ratio
            )

            # Head direction is a gaze approximation, not independent gaze tracking.
            if "Forward" in head_direction:
                gaze_direction = "Looking Forward"
            elif "Left" in head_direction:
                gaze_direction = "Looking Left"
            elif "Right" in head_direction:
                gaze_direction = "Looking Right"
            elif "Up" in head_direction:
                gaze_direction = "Looking Up"
            elif "Down" in head_direction:
                gaze_direction = "Looking Down"
            else:
                gaze_direction = "Unknown"

            if person_index is not None:
                person_box = person_boxes[person_index]
                person_box_output = {
                    "x": person_box[0],
                    "y": person_box[1],
                    "width": person_box[2] - person_box[0],
                    "height": person_box[3] - person_box[1]
                }
            else:
                person_box_output = None

            faces.append({
                "person_id": person_id,
                "face_detected": True,
                "face_box": face_box,
                "person_box": person_box_output,
                "head_direction": head_direction,
                "yaw": round(yaw, 2),
                "pitch": round(pitch, 2),
                "roll": round(roll, 2),
                "eye_aspect_ratio": round(ear, 3),
                "ear": round(ear, 3),
                "eye_status": eye_status,
                "eye_closed_duration": round(eye_closed_duration, 2),
                "is_drowsy": is_drowsy,
                "mouth_ratio": round(mouth_ratio, 3),
                "possible_yawn": possible_yawn,
                "yawn_duration": round(yawn_duration, 2),
                "gaze_direction": gaze_direction
            })

    visible_faces = len(faces)
    faces_not_detected = max(0, total_people - visible_faces)

    return {
        "total_people": total_people,
        "visible_faces": visible_faces,
        "faces_not_detected": faces_not_detected,
        "faces": faces
    }