
from collections import defaultdict

import cv2
import numpy as np
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer


class ClassroomAttentionScorer:
    """
    Calculates an individual classroom attention score (0-100)
    using emotion, head pose, eye/mouth metrics and temporal EMA.
    """

    EMOTION_NAMES = [
        "Anger",
        "Contempt",
        "Disgust",
        "Fear",
        "Happiness",
        "Neutral",
        "Sadness",
        "Surprise",
    ]

    EMOTION_WEIGHTS = np.array(
        [0.25, 0.20, 0.20, 0.45, 0.85, 1.00, 0.50, 0.85],
        dtype=np.float32,
    )

    def __init__(self, alpha=0.2):
        self.recognizer = HSEmotionRecognizer(
            model_name="enet_b0_8_best_vgaf"
        )
        self.alpha = alpha
        self.previous_scores = {}

    @staticmethod
    def clamp(value, low=0.0, high=1.0):
        return max(low, min(high, float(value)))

    def calculate_emotion_score(self, face_crop):
        """
        Input face_crop: OpenCV BGR image.
        Returns normalized emotion score and dominant emotion.
        """
        if face_crop is None or face_crop.size == 0:
            raise ValueError("Face crop is empty")

        rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

        emotion_name, probabilities = self.recognizer.predict_emotions(
            rgb_face,
            logits=False
        )

        probabilities = np.asarray(
            probabilities, dtype=np.float32
        ).reshape(-1)

        if len(probabilities) != 8:
            raise ValueError(
                f"Expected 8 emotion probabilities, got {len(probabilities)}"
            )

        # Ensure probabilities are valid and normalized.
        probabilities = np.clip(probabilities, 0.0, None)
        total = probabilities.sum()

        if total <= 0:
            raise ValueError("Invalid emotion probabilities")

        probabilities /= total

        emotion_score = float(
            np.dot(probabilities, self.EMOTION_WEIGHTS)
        )

        dominant_index = int(np.argmax(probabilities))
        dominant_emotion = self.EMOTION_NAMES[dominant_index]

        return self.clamp(emotion_score), dominant_emotion

    def calculate_gaze_score(self, yaw, pitch):
        """
        Full score inside the comfortable range.
        Linear decay outside it, reaching zero at the limits.
        """
        yaw = abs(float(yaw))
        pitch = abs(float(pitch))

        yaw_score = (
            1.0 if yaw <= 20
            else self.clamp((60 - yaw) / 40)
        )

        pitch_score = (
            1.0 if pitch <= 15
            else self.clamp((45 - pitch) / 30)
        )

        return min(yaw_score, pitch_score)

    def calculate_alertness_score(self, ear, mar):
        """
        Sleeping: 0.0
        Yawning: 0.4
        Otherwise: 1.0
        """
        if float(ear) < 0.20:
            return 0.0

        if float(mar) > 0.65:
            return 0.4

        return 1.0

    def calculate_frame_score(self, emotion_score,
                              gaze_score, alertness_score):

        if alertness_score == 0.0:
            return 0.0

        return 100.0 * (
            0.35 * emotion_score
            + 0.45 * gaze_score
            + 0.20 * alertness_score
        )

    def update_student(
        self,
        track_id,
        face_crop,
        yaw,
        pitch,
        ear,
        mar,
    ):
        """
        Calculates and smooths one student's score.
        Call once per detected student per frame.
        """

        emotion_score, dominant_emotion = (
            self.calculate_emotion_score(face_crop)
        )

        gaze_score = self.calculate_gaze_score(yaw, pitch)

        alertness_score = self.calculate_alertness_score(
            ear, mar
        )

        frame_score = self.calculate_frame_score(
            emotion_score,
            gaze_score,
            alertness_score,
        )

        previous = self.previous_scores.get(track_id)

        if previous is None:
            smoothed_score = frame_score
        else:
            smoothed_score = (
                self.alpha * frame_score
                + (1.0 - self.alpha) * previous
            )

        self.previous_scores[track_id] = smoothed_score

        return {
            "track_id": track_id,
            "attention_score": round(smoothed_score, 2),
            "frame_score": round(frame_score, 2),
            "emotion_score": round(emotion_score, 4),
            "gaze_score": round(gaze_score, 4),
            "alertness_score": round(alertness_score, 2),
            "dominant_emotion": dominant_emotion,
        }

    def remove_lost_tracks(self, active_track_ids):
        """
        Remove EMA history for students no longer being tracked.
        """
        active_track_ids = set(active_track_ids)

        self.previous_scores = {
            track_id: score
            for track_id, score in self.previous_scores.items()
            if track_id in active_track_ids
        }
