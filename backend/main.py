
import os
import tempfile
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np

from deepface import DeepFace
from emotion_model import predict_emotion

from class_monitor import (
    analyze_classroom_frame,
    reset_classroom_tracking
)

from udl_recommendations import get_udl_recommendations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(title="ClassVision AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
        "http://localhost:5176",
        "http://127.0.0.1:5176",
        "http://localhost:5177",
        "http://127.0.0.1:5177",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# SESSION COUNTERS
# =========================================================

SESSION_COUNTS = Counter({
    "attentive": 0,
    "possibly": 0,
    "distracted": 0,
    "drowsy": 0,
    "unknown": 0,
})

SESSION_FRAMES = 0


def get_status_category(face):

    status = str(
        face.get("attention_status", "unknown")
    ).lower().strip()

    if (
        face.get("is_drowsy") is True
        or face.get("possible_yawn") is True
        or "drows" in status
        or "eyes possibly closed" in status
    ):
        return "drowsy"

    if status in ("attentive", "focused"):
        return "attentive"

    if status == "possibly attentive":
        return "possibly"

    if status in (
        "distracted",
        "possible looking away",
    ):
        return "distracted"

    return "unknown"


def add_to_session(faces):

    global SESSION_FRAMES

    SESSION_FRAMES += 1

    for face in faces:
        SESSION_COUNTS[get_status_category(face)] += 1


def get_session_summary():

    total = sum(SESSION_COUNTS.values())

    percentages = {
        category: (
            round(count * 100 / total, 1)
            if total > 0 else 0
        )
        for category, count in SESSION_COUNTS.items()
    }

    assessed = (
        SESSION_COUNTS["attentive"]
        + SESSION_COUNTS["possibly"]
        + SESSION_COUNTS["distracted"]
        + SESSION_COUNTS["drowsy"]
    )

    attention_percentage = (
        round(
            SESSION_COUNTS["attentive"] * 100 / assessed,
            1,
        )
        if assessed > 0 else None
    )

    return {
        "attentive": SESSION_COUNTS["attentive"],
        "possibly_attentive": SESSION_COUNTS["possibly"],
        "distracted": SESSION_COUNTS["distracted"],
        "drowsy": SESSION_COUNTS["drowsy"],
        "unknown": SESSION_COUNTS["unknown"],
        "total_observations": total,
        "analyzed_frames": SESSION_FRAMES,
        "percentages": percentages,
        "attention_percentage": attention_percentage,
    }


def reset_session_counts():

    global SESSION_FRAMES

    for category in (
        "attentive",
        "possibly",
        "distracted",
        "drowsy",
        "unknown",
    ):
        SESSION_COUNTS[category] = 0

    SESSION_FRAMES = 0


# =========================================================
# MEDIAPIPE FACE LANDMARKS, EAR, MAR AND HEAD POSE
# =========================================================

def detect_head_directions(frame):

    height, width = frame.shape[:2]
    detections = []

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=10,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return detections

        def distance(p1, p2):
            return float(
                np.linalg.norm(
                    np.array(p1) - np.array(p2)
                )
            )

        def get_point(points, index):
            return (
                points[index].x * width,
                points[index].y * height,
            )

        def calculate_ear(points):

            left_vertical = (
                distance(
                    get_point(points, 160),
                    get_point(points, 144)
                )
                + distance(
                    get_point(points, 158),
                    get_point(points, 153)
                )
            ) / 2

            left_horizontal = distance(
                get_point(points, 33),
                get_point(points, 133),
            )

            left_ear = left_vertical / (
                left_horizontal + 1e-6
            )

            right_vertical = (
                distance(
                    get_point(points, 385),
                    get_point(points, 380)
                )
                + distance(
                    get_point(points, 387),
                    get_point(points, 373)
                )
            ) / 2

            right_horizontal = distance(
                get_point(points, 362),
                get_point(points, 263),
            )

            right_ear = right_vertical / (
                right_horizontal + 1e-6
            )

            return (left_ear + right_ear) / 2

        def calculate_mar(points):

            vertical = distance(
                get_point(points, 13),
                get_point(points, 14),
            )

            horizontal = distance(
                get_point(points, 78),
                get_point(points, 308),
            )

            return vertical / (horizontal + 1e-6)

        model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ], dtype=np.float64)

        for face in results.multi_face_landmarks:

            points = face.landmark

            ear = calculate_ear(points)
            mar = calculate_mar(points)

            image_points = np.array([
                get_point(points, 1),
                get_point(points, 152),
                get_point(points, 33),
                get_point(points, 263),
                get_point(points, 61),
                get_point(points, 291),
            ], dtype=np.float64)

            focal_length = width

            camera_matrix = np.array([
                [focal_length, 0, width / 2],
                [0, focal_length, height / 2],
                [0, 0, 1],
            ], dtype=np.float64)

            distortion = np.zeros((4, 1))

            success, rotation_vector, translation_vector = (
                cv2.solvePnP(
                    model_points,
                    image_points,
                    camera_matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            )

            yaw = 0.0
            pitch = 0.0
            roll = 0.0

            if success:

                rotation_matrix, _ = cv2.Rodrigues(
                    rotation_vector
                )

                angles = cv2.RQDecomp3x3(
                    rotation_matrix
                )[0]

                pitch = float(angles[0])
                yaw = float(angles[1])
                roll = float(angles[2])

                if pitch > 90:
                    pitch -= 180
                elif pitch < -90:
                    pitch += 180

            if abs(yaw) > 25:
                direction = (
                    "Looking Left" if yaw < 0
                    else "Looking Right"
                )

            elif abs(pitch) > 25:
                direction = (
                    "Looking Down" if pitch > 0
                    else "Looking Up"
                )

            else:
                direction = "Facing Forward"

            xs = [point.x * width for point in points]
            ys = [point.y * height for point in points]

            x1 = max(0, int(min(xs)))
            y1 = max(0, int(min(ys)))
            x2 = min(width, int(max(xs)))
            y2 = min(height, int(max(ys)))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "direction": direction,
                "yaw": round(yaw, 2),
                "pitch": round(pitch, 2),
                "roll": round(roll, 2),
                "ear": round(float(ear), 3),
                "mar": round(float(mar), 3),
                "box": {
                    "x": x1,
                    "y": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                },
            })

    return detections


# =========================================================
# MATCH DEEPFACE BOX WITH MEDIAPIPE BOX
# =========================================================

def match_head_direction(face_box, head_directions):

    face_cx = (
        face_box["x"] + face_box["width"] / 2
    )

    face_cy = (
        face_box["y"] + face_box["height"] / 2
    )

    best_match = None
    best_distance = float("inf")

    face_scale = max(
        face_box["width"],
        face_box["height"],
        1,
    )

    for detected in head_directions:

        box = detected["box"]

        head_cx = box["x"] + box["width"] / 2
        head_cy = box["y"] + box["height"] / 2

        distance = (
            (face_cx - head_cx) ** 2
            + (face_cy - head_cy) ** 2
        ) ** 0.5

        if (
            distance < best_distance
            and distance < face_scale
        ):
            best_distance = distance
            best_match = detected

    return best_match or {
        "direction": "Unknown",
        "yaw": None,
        "pitch": None,
        "roll": None,
        "ear": None,
        "mar": None,
    }


# =========================================================
# FALLBACK ATTENTION CLASSIFICATION
# =========================================================

def classify_attention(measurements):

    ear = measurements.get("ear")
    direction = measurements.get(
        "direction",
        "Unknown"
    )

    if direction == "Unknown":
        return "Unknown", None

    if direction in (
        "Looking Left",
        "Looking Right",
        "Looking Up",
        "Looking Down",
    ):
        return "Possible looking away", 35

    if direction == "Facing Forward":

        if ear is not None and ear < 0.16:
            return "Eyes possibly closed", 50

        if ear is not None:
            return "Possibly attentive", 85

        return "Possibly attentive", 70

    return "Unknown", None


# =========================================================
# MATCH ATTENTION MODEL SCORES WITH EMOTION FACES
# =========================================================

def match_attention_scores(
    emotion_faces,
    attention_faces
):

    used_attention_faces = set()

    for face in emotion_faces:

        face_box = (
            face.get("face_box")
            or face.get("box")
        )

        if not face_box:
            continue

        fx = face_box.get("x", 0)
        fy = face_box.get("y", 0)
        fw = face_box.get("width", 0)
        fh = face_box.get("height", 0)

        if fw <= 0 or fh <= 0:
            continue

        face_cx = fx + fw / 2
        face_cy = fy + fh / 2

        best_match = None
        best_distance = float("inf")
        best_index = None

        for index, attention_face in enumerate(
            attention_faces
        ):

            if index in used_attention_faces:
                continue

            attention_box = (
                attention_face.get("face_box")
                or attention_face.get("box")
            )

            if not attention_box:
                continue

            ax = attention_box.get("x", 0)
            ay = attention_box.get("y", 0)
            aw = attention_box.get("width", 0)
            ah = attention_box.get("height", 0)

            if aw <= 0 or ah <= 0:
                continue

            attention_cx = ax + aw / 2
            attention_cy = ay + ah / 2

            distance = (
                (face_cx - attention_cx) ** 2
                + (face_cy - attention_cy) ** 2
            ) ** 0.5

            if distance < best_distance:
                best_distance = distance
                best_match = attention_face
                best_index = index

        if best_match is None:
            continue

        max_distance = max(fw, fh) * 0.75

        if best_distance > max_distance:
            continue

        used_attention_faces.add(best_index)

        fields = [
            "attention_score",
            "frame_score",
            "emotion_score",
            "gaze_score",
            "alertness_score",
            "head_direction",
            "gaze_direction",
            "yaw",
            "pitch",
            "roll",
            "ear",
            "eye_aspect_ratio",
            "eye_status",
            "is_drowsy",
            "possible_yawn",
            "mouth_ratio",
            "dominant_emotion",
        ]

        for key in fields:

            if key in best_match:
                face[key] = best_match[key]

        score = face.get("attention_score")

        if score is not None:

            if score >= 70:
                face["attention_status"] = (
                    "Possibly attentive"
                )

            elif score >= 40:
                face["attention_status"] = "Uncertain"

            else:
                face["attention_status"] = (
                    "Possible looking away"
                )

        else:
            face["attention_status"] = "Unknown"

    return emotion_faces


# =========================================================
# EMOTION + FACE ANALYSIS
# =========================================================

def detect_emotions(frame):

    height, width = frame.shape[:2]

    # Detect actual face locations with MediaPipe.
    head_directions = detect_head_directions(frame)
    print("MAIN MEDIAPIPE FACE COUNT:", len(head_directions))
    print("MAIN FRAME SHAPE:", frame.shape)
    # Run DeepFace emotion detection.
    results = DeepFace.analyze(
        img_path=frame,
        actions=["emotion"],
        detector_backend="opencv",
        enforce_detection=False,
        silent=True,
    )

    if isinstance(results, dict):
        results = [results]

    regions = []

    for item in results:

        region = item.get("region", {})

        x = max(0, int(region.get("x", 0)))
        y = max(0, int(region.get("y", 0)))

        face_width = int(region.get("w", 0))
        face_height = int(region.get("h", 0))

        x2 = min(width, x + face_width)
        y2 = min(height, y + face_height)

        is_full_image = (
            x <= 5
            and y <= 5
            and face_width >= width * 0.90
            and face_height >= height * 0.90
        )

        if (
            face_width <= 0
            or face_height <= 0
            or x2 <= x
            or y2 <= y
            or is_full_image
        ):
            continue

        regions.append({
            "x": x,
            "y": y,
            "width": x2 - x,
            "height": y2 - y,
        })

    # Use MediaPipe boxes if DeepFace gives no valid boxes.
    if not regions:

        for detection in head_directions:

            box = detection.get("box")

            if box:
                regions.append(box)

    predictions = []

    for face_box in regions:

        x = face_box["x"]
        y = face_box["y"]

        face_width = face_box["width"]
        face_height = face_box["height"]

        x2 = min(width, x + face_width)
        y2 = min(height, y + face_height)

        face_crop = frame[y:y2, x:x2]

        if face_crop.size == 0:
            continue

        measurements = match_head_direction(
            face_box,
            head_directions,
        )

        face_rgb = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB,
        )

        print("Detected face crop:", face_rgb.shape)

        emotion, confidence = predict_emotion(face_rgb)

        print("FINAL EMOTION:", emotion)
        print("FINAL CONFIDENCE:", confidence)

        attention_status, attention_score = (
            classify_attention(measurements)
        )

        ear = measurements["ear"]
        mar = measurements["mar"]

        predictions.append({

            "face_id": len(predictions) + 1,
            "person_id": len(predictions) + 1,

            "emotion": emotion,
            "emotion_confidence": confidence,

            "attention_status": attention_status,
            "attention_score": attention_score,

            "head_direction": measurements["direction"],

            "yaw": measurements["yaw"],
            "pitch": measurements["pitch"],
            "roll": measurements["roll"],

            "head_pose": {
                "yaw": measurements["yaw"],
                "pitch": measurements["pitch"],
                "roll": measurements["roll"],
            },

            "ear": ear,
            "eye_aspect_ratio": ear,

            "eye_status": (
                "Closed"
                if ear is not None and ear < 0.18
                else "Open"
                if ear is not None
                else "Unknown"
            ),

            "gaze_direction": "Not measured",

            "eyes_appear_closed": (
                ear is not None and ear < 0.18
            ),

            "mouth_aspect_ratio": mar,

            "possible_yawn": (
                mar is not None and mar > 0.6
            ),

            "is_drowsy": (
                ear is not None and ear < 0.16
            ),

            "box": face_box,
            "face_box": face_box,
        })

    return predictions


# =========================================================
# BUILD API RESPONSE
# =========================================================

def build_response(media_type, faces, **extra):

    total_faces = len(faces)

    focused_count = sum(
        get_status_category(face) == "attentive"
        for face in faces
    )

    possibly_count = sum(
        get_status_category(face) == "possibly"
        for face in faces
    )

    distracted_count = sum(
        get_status_category(face) == "distracted"
        for face in faces
    )

    drowsy_count = sum(
        get_status_category(face) == "drowsy"
        for face in faces
    )

    unknown_count = sum(
        get_status_category(face) == "unknown"
        for face in faces
    )

    known_faces = [
        face for face in faces
        if face.get("attention_score") is not None
    ]

    attention_percentage = (
        round(
            sum(
                face["attention_score"]
                for face in known_faces
            ) / len(known_faces),
            1,
        )
        if known_faces else 0.0
    )

    engagement_percentage = attention_percentage

    emotion_summary = {}

    for face in faces:

        emotion = face.get("emotion", "unknown")

        emotion_summary[emotion] = (
            emotion_summary.get(emotion, 0) + 1
        )

    return {
        "media_type": media_type,

        "total_people": total_faces,
        "people_detected": total_faces,
        "visible_faces": total_faces,
        "face_count": total_faces,

        "faces": faces,

        "focused_count": focused_count,
        "possibly_attentive_count": possibly_count,
        "distracted_count": distracted_count,
        "drowsy_count": drowsy_count,
        "unknown_count": unknown_count,

        "attention_percentage": attention_percentage,
        "engagement_percentage": engagement_percentage,

        "emotion_summary": emotion_summary,

        "session_summary": get_session_summary(),

        **extra,
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/")
def home():

    return {
        "message": "ClassVision AI Backend is running"
    }


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "ClassVision AI",
    }


@app.get("/ping")
def ping():

    return {"message": "pong"}


# =========================================================
# RESET SESSION
# =========================================================

@app.post("/session/reset")
def reset_session():

    reset_session_counts()
    reset_classroom_tracking()

    return {
        "message": "Session summary reset successfully",
        "session_summary": get_session_summary(),
    }


# =========================================================
# IMAGE AND VIDEO ANALYSIS
# =========================================================

@app.post("/analyze")
async def analyze_media(file: UploadFile = File(...)):

    content = await file.read()

    if not content:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    filename = (file.filename or "").lower()
    content_type = file.content_type or ""

    is_image = (
        content_type.startswith("image/")
        or filename.endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
    )

    is_video = (
        content_type.startswith("video/")
        or filename.endswith(
            (".mp4", ".avi", ".mov", ".mkv", ".webm")
        )
    )

    # =====================================================
    # IMAGE ANALYSIS
    # =====================================================

    if is_image:

        frame = cv2.imdecode(
            np.frombuffer(content, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        if frame is None:

            raise HTTPException(
                status_code=400,
                detail="Could not read this image.",
            )

        image_height, image_width = frame.shape[:2]

        try:

            faces = detect_emotions(frame)

            attention_result = analyze_classroom_frame(frame)

            attention_faces = attention_result.get(
                "faces",
                []
            )

            print("ATTENTION RESULT:", attention_result)

            faces = match_attention_scores(
                faces,
                attention_faces,
            )

            print("FINAL FACES WITH ATTENTION:", faces)

            print(
                "FINAL ATTENTION SCORES:",
                [
                    face.get("attention_score")
                    for face in faces
                ]
            )

            print(
                "FINAL ATTENTION STATUSES:",
                [
                    face.get("attention_status")
                    for face in faces
                ]
            )

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=f"Image analysis failed: {str(exc)}",
            ) from exc

        add_to_session(faces)

        return build_response(
            "image",
            faces,
            image_width=image_width,
            image_height=image_height,
            udl_recommendations=get_udl_recommendations(
                faces,
                attention_percentage=None)
            
        )

    # =====================================================
    # VIDEO ANALYSIS
    # =====================================================

    if is_video:

        extension = (
            os.path.splitext(filename)[1]
            or ".mp4"
        )

        temp_path = None
        capture = None

        try:

            with tempfile.NamedTemporaryFile(
                suffix=extension,
                delete=False,
            ) as temp:

                temp.write(content)
                temp_path = temp.name

            capture = cv2.VideoCapture(temp_path)

            if not capture.isOpened():

                raise HTTPException(
                    status_code=400,
                    detail="Could not open this video.",
                )

            fps = capture.get(cv2.CAP_PROP_FPS)

            step = (
                max(1, int(fps))
                if fps > 0 else 15
            )

            best_faces = []
            frame_number = 0
            sampled_frames = 0

            video_counts = Counter({
                "attentive": 0,
                "possibly": 0,
                "distracted": 0,
                "drowsy": 0,
                "unknown": 0,
            })

            video_observations = 0
            video_attention_scores = []

            reset_classroom_tracking()

            while True:

                ok, frame = capture.read()

                if not ok:
                    break

                if frame_number % step == 0:

                    sampled_frames += 1

                    try:

                        frame_faces = detect_emotions(frame)

                        attention_result = (
                            analyze_classroom_frame(frame)
                        )

                        attention_faces = (
                            attention_result.get("faces", [])
                        )

                        frame_faces = match_attention_scores(
                            frame_faces,
                            attention_faces,
                        )

                        for face in frame_faces:

                            category = get_status_category(
                                face
                            )

                            video_counts[category] += 1
                            video_observations += 1

                            score = face.get(
                                "attention_score"
                            )

                            if score is not None:
                                video_attention_scores.append(
                                    score
                                )

                        if len(frame_faces) > len(best_faces):
                            best_faces = frame_faces

                    except Exception as exc:

                        print(
                            f"Skipping frame {frame_number}: {exc}"
                        )

                frame_number += 1

            if sampled_frames == 0:

                raise HTTPException(
                    status_code=400,
                    detail="No readable video frames were found.",
                )

            global SESSION_FRAMES

            SESSION_FRAMES += sampled_frames

            for category, count in video_counts.items():
                SESSION_COUNTS[category] += count

            video_summary = get_session_summary()

            video_attention_percentage = (
                round(
                    sum(video_attention_scores)
                    / len(video_attention_scores),
                    1,
                )
                if video_attention_scores else 0.0
            )

            print(
                "VIDEO ATTENTION SCORE:",
                video_attention_percentage,
            )

            print(
                "VIDEO FACE SCORES:",
                video_attention_scores,
            )

            return build_response(
                "video",
                best_faces,

                udl_recommendations=get_udl_recommendations(
                    best_faces,
                    attention_percentage=video_attention_percentage
                ),
                

                sampled_frames=sampled_frames,
                video_observations=video_observations,

                attention_percentage=video_attention_percentage,
                engagement_percentage=video_attention_percentage,

                video_summary={
                    "attentive": video_counts["attentive"],
                    "possibly_attentive": video_counts["possibly"],
                    "distracted": video_counts["distracted"],
                    "drowsy": video_counts["drowsy"],
                    "unknown": video_counts["unknown"],
                },

                session_summary=video_summary,
            )

        except HTTPException:
            raise

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=f"Video analysis failed: {str(exc)}",
            ) from exc

        finally:

            if capture is not None:
                capture.release()

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    raise HTTPException(
        status_code=400,
        detail="Please upload a supported image or video.",
    )
