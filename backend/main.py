
import os
import cv2
import math
import tempfile
import numpy as np

from collections import Counter

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from deepface import DeepFace

from class_monitor import (
    analyze_classroom_frame,
    reset_classroom_tracking
)


# =========================================================
# FASTAPI CONFIGURATION
# =========================================================

app = FastAPI(title="ClassVision API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://localhost:5176",
        "http://localhost:5177"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =========================================================
# ATTENTION WEIGHTS
# =========================================================

HEAD_WEIGHT = 0.40
EYE_WEIGHT = 0.35
GAZE_WEIGHT = 0.15
MOUTH_WEIGHT = 0.10

EAR_CLOSED = 0.17
EAR_PARTIAL = 0.21

DROWSY_CLOSED_SECONDS = 2.0


# =========================================================
# BASIC HELPERS
# =========================================================

def safe_float(value):

    try:
        if value is None:
            return None

        result = float(value)

        if not math.isfinite(result):
            return None

        return result

    except (ValueError, TypeError):
        return None


def contains_direction(value, words):

    value = str(value or "").lower().strip()

    return any(word in value for word in words)


# =========================================================
# EMOTION DETECTION
# =========================================================

def detect_emotion(face_crop):

    try:
        if face_crop is None or face_crop.size == 0:
            return "Unknown", 0.0

        result = DeepFace.analyze(
            img_path=face_crop,
            actions=["emotion"],
            detector_backend="skip",
            enforce_detection=False,
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        emotion = result.get("dominant_emotion", "Unknown")
        emotion_scores = result.get("emotion", {})

        confidence = safe_float(
            emotion_scores.get(emotion, 0)
        )

        return emotion, round(confidence or 0, 2)

    except Exception as error:
        print("Emotion detection error:", error)
        return "Unknown", 0.0


# =========================================================
# ATTENTION SCORE AND STATUS
# =========================================================

def calculate_attention_score(face):

    if not face or not face.get("face_detected", True):
        return {
            "attention_score": None,
            "attention_status": "Unknown"
        }

    head = str(face.get("head_direction", "Unknown")).lower()
    gaze = str(face.get("gaze_direction", "Unknown")).lower()
    eye_status = str(face.get("eye_status", "Unknown")).lower()

    ear = safe_float(
        face.get("eye_aspect_ratio", face.get("ear"))
    )

    closed_duration = safe_float(
        face.get("eye_closed_duration")
    ) or 0.0

    possible_yawn = bool(face.get("possible_yawn", False))

    # Eye state
    if eye_status == "open":
        eyes_open = True
    elif eye_status in ["closed", "partially closed"]:
        eyes_open = False
    elif ear is not None:
        eyes_open = ear >= EAR_PARTIAL
    else:
        eyes_open = None

    # Direction
    head_forward = "forward" in head or "straight" in head
    head_away = any(x in head for x in ["left", "right", "up", "down"])

    gaze_forward = "forward" in gaze or "straight" in gaze
    gaze_away = any(x in gaze for x in ["left", "right", "up", "down"])

    # Scores
    head_score = 100 if head_forward else 40 if head_away else 50
    eye_score = 100 if eyes_open is True else 0 if eyes_open is False else 50
    gaze_score = 100 if gaze_forward else 40 if gaze_away else 50
    mouth_score = 70 if possible_yawn else 100

    score = (
        head_score * HEAD_WEIGHT +
        eye_score * EYE_WEIGHT +
        gaze_score * GAZE_WEIGHT +
        mouth_score * MOUTH_WEIGHT
    )

    # Drowsiness requires sustained eye closure.
    if closed_duration >= DROWSY_CLOSED_SECONDS and eyes_open is not True:
        status = "Drowsy"

    # Strong evidence of looking forward.
    elif head_forward and eyes_open is True and gaze_forward:
        status = "Attentive"

    # Head and gaze both indicate looking away.
    elif head_away and gaze_away:
        status = "Distracted"

    # One indicator suggests looking away.
    elif head_away or gaze_away:
        status = "Possibly attentive"

    elif eyes_open is False:
        status = "Possibly attentive"

    else:
        status = "Possibly attentive"

    return {
        "attention_score": round(score, 2),
        "attention_status": status
    }

# =========================================================
# FACE COORDINATES
# =========================================================

def get_face_coordinates(face):

    box = face.get("face_box") or face.get("box")

    if isinstance(box, dict):

        x = box.get("x")
        y = box.get("y")
        width = box.get("width")
        height = box.get("height")

        if None not in (x, y, width, height):

            return (
                int(x),
                int(y),
                int(x + width),
                int(y + height)
            )

    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return tuple(map(int, box[:4]))

    return None


# =========================================================
# ANALYZE ONE FRAME
# =========================================================

def analyze_frame(frame):

    if frame is None:
        raise ValueError("Invalid frame.")

    # YOLO + MediaPipe + head pose + eye tracking.
    detection = analyze_classroom_frame(frame)

    height, width = frame.shape[:2]

    output_faces = []

    for index, face in enumerate(
        detection.get("faces", [])
    ):

        coordinates = get_face_coordinates(face)

        emotion = "Unknown"
        emotion_confidence = 0.0

        # -------------------------------------------------
        # EMOTION DETECTION
        # -------------------------------------------------

        if coordinates:

            x1, y1, x2, y2 = coordinates

            x1 = max(0, min(width, x1))
            x2 = max(0, min(width, x2))

            y1 = max(0, min(height, y1))
            y2 = max(0, min(height, y2))

            if x2 > x1 and y2 > y1:

                face_crop = frame[y1:y2, x1:x2]

                emotion, emotion_confidence = detect_emotion(
                    face_crop
                )

        # -------------------------------------------------
        # ATTENTION DETECTION
        # -------------------------------------------------

        attention = calculate_attention_score(face)
        print(
           "HEAD POSE DEBUG:",
           "YAW =", face.get("yaw"),
           "PITCH =", face.get("pitch"),
         "ROLL =", face.get("roll"),
         "MAR =", face.get("mar"),
         "YAWN =", face.get("possible_yawn")
         )

        output_face = {
            **face,

            "emotion": emotion,
            "emotion_confidence": emotion_confidence,

            "attention_score": attention["attention_score"],
            "attention_status": attention["attention_status"],

            "face_box": face.get("face_box"),
            "person_box": face.get("person_box")
        }

        output_faces.append(output_face)

        # -------------------------------------------------
        # DEBUG INFORMATION
        # -------------------------------------------------

        print(
            f"FACE {index + 1} | "
            f"ID={face.get('person_id')} | "
            f"HEAD={face.get('head_direction')} | "
            f"YAW={face.get('yaw')} | "
            f"PITCH={face.get('pitch')} | "
            f"EYES={face.get('eye_status')} | "
            f"EAR={face.get('ear')} | "
            f"GAZE={face.get('gaze_direction')} | "
            f"ATTENTION={attention['attention_score']} | "
            f"STATUS={attention['attention_status']}"
        )

    return {
        "total_people": detection.get("total_people", 0),

        "visible_faces": detection.get("visible_faces", len(output_faces)),

        "faces_not_detected": detection.get(
            "faces_not_detected", 0
        ),

        "faces": output_faces,

        "image_width": width,
        "image_height": height
    }


# =========================================================
# BUILD CLASS RESPONSE
# =========================================================

def build_response(frame_results):

    faces = frame_results.get("faces", [])

    counts = {
        "attentive": 0,
        "possibly_attentive": 0,
        "distracted": 0,
        "drowsy": 0,
        "unknown": 0
    }

    scores = []
    emotion_counts = Counter()

    for face in faces:

        status = str(
            face.get("attention_status", "Unknown")
        ).lower().strip()

        if status in ["attentive", "focused"]:
            counts["attentive"] += 1

        elif status == "possibly attentive":
            counts["possibly_attentive"] += 1

        elif status in [
            "distracted",
            "possible looking away"
        ]:
            counts["distracted"] += 1

        elif "drows" in status:
            counts["drowsy"] += 1

        else:
            counts["unknown"] += 1

        score = safe_float(
            face.get("attention_score")
        )

        if score is not None:
            scores.append(score)

        emotion = face.get("emotion", "Unknown")

        if emotion and emotion != "Unknown":
            emotion_counts[emotion] += 1

    assessed_count = (
        counts["attentive"] +
        counts["possibly_attentive"] +
        counts["distracted"] +
        counts["drowsy"]
    )

    # Percentage classified as fully attentive.
    attention_percentage = (
        counts["attentive"] / assessed_count * 100
        if assessed_count > 0
        else None
    )

    # Average numerical attention score.
    engagement_percentage = (
        sum(scores) / len(scores)
        if scores
        else None
    )

    return {
        **frame_results,

        "attentive_count": counts["attentive"],
        "possibly_attentive_count": counts["possibly_attentive"],
        "distracted_count": counts["distracted"],
        "drowsy_count": counts["drowsy"],
        "unknown_count": counts["unknown"],

        "focused_count": counts["attentive"],
        "assessed_count": assessed_count,

        "attention_percentage": (
            round(attention_percentage, 2)
            if attention_percentage is not None
            else None
        ),

        "engagement_percentage": (
            round(engagement_percentage, 2)
            if engagement_percentage is not None
            else None
        ),

        "emotion_summary": dict(emotion_counts),
        "scored_face_count": len(scores)
    }


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():

    return {
        "message": "ClassVision AI API is running"
    }


# =========================================================
# HEALTH
# =========================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# =========================================================
# IMAGE ANALYSIS
# =========================================================

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):

    filename = file.filename or ""

    # Preserve tracking for webcam requests.
    if filename != "camera.jpg":
        reset_classroom_tracking()

    contents = await file.read()

    if not contents:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:

        raise HTTPException(
            status_code=400,
            detail="Could not read uploaded image."
        )

    try:

        result = analyze_frame(frame)

        return build_response(result)

    except Exception as error:

        print("Image analysis error:", error)

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =========================================================
# VIDEO ANALYSIS
# =========================================================

@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):

    suffix = os.path.splitext(
        file.filename or "video.mp4"
    )[1] or ".mp4"

    temp_path = None

    reset_classroom_tracking()

    try:

        contents = await file.read()

        if not contents:

            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty."
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(contents)
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():

            raise HTTPException(
                status_code=400,
                detail="Could not open uploaded video."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0:
            fps = 25.0

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        # Analyze approximately 5 frames per second.
        frame_interval = max(
            1,
            int(round(fps / 5))
        )

        sampled_results = []
        sampled_frames = 0

        frame_index = 0

        selected_result = None
        max_people = -1

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_index % frame_interval == 0:

                    result = analyze_frame(frame)

                    sampled_results.append(result)
                    sampled_frames += 1

                    people = result.get("total_people", 0)

                    if people > max_people:

                        max_people = people
                        selected_result = result

                frame_index += 1

        finally:

            cap.release()

        if not sampled_results:

            raise HTTPException(
                status_code=400,
                detail="No frames could be analyzed."
            )

        if selected_result is None:
            selected_result = sampled_results[-1]

        final_response = build_response(
            selected_result
        )

        # -------------------------------------------------
        # AVERAGE SCORES ACROSS SAMPLED FRAMES
        # -------------------------------------------------

        frame_attention_scores = []
        frame_engagement_scores = []

        for result in sampled_results:

            frame_response = build_response(result)

            attention_value = frame_response.get(
                "attention_percentage"
            )

            engagement_value = frame_response.get(
                "engagement_percentage"
            )

            if attention_value is not None:
                frame_attention_scores.append(
                    attention_value
                )

            if engagement_value is not None:
                frame_engagement_scores.append(
                    engagement_value
                )

        final_response["attention_percentage"] = (

            round(
                sum(frame_attention_scores) /
                len(frame_attention_scores),
                2
            )

            if frame_attention_scores
            else None
        )

        final_response["engagement_percentage"] = (

            round(
                sum(frame_engagement_scores) /
                len(frame_engagement_scores),
                2
            )

            if frame_engagement_scores
            else None
        )

        final_response["sampled_frames"] = sampled_frames
        final_response["total_video_frames"] = total_frames
        final_response["video_fps"] = fps

        return final_response

    except HTTPException:

        raise

    except Exception as error:

        print("Video analysis error:", error)

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        reset_classroom_tracking()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
