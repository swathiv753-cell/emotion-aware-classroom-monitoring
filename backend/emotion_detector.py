
import logging
import numpy as np
from emotion_model import predict_emotion

logger = logging.getLogger(__name__)




def predict_emotion(face_crop):
    if face_crop is None or face_crop.size == 0:
        return "unknown", 0.0

    try:
        emotion, scores = emotion_model.predict_emotions(
            face_crop,
            logits=False
        )

        confidence = round(float(np.max(scores)) * 100, 2)
        return str(emotion).lower(), confidence

    except Exception:
        logger.exception("HSEmotion prediction failed.")
        return "unknown", 0.0
