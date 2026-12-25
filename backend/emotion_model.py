
import logging
import torch
import numpy as np
from hsemotion.facial_emotions import HSEmotionRecognizer

logger = logging.getLogger(__name__)

# Allow loading the trusted HSEmotion checkpoint
_original_torch_load = torch.load

def compatible_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)

torch.load = compatible_torch_load

# Load the model once
emotion_model = HSEmotionRecognizer(
    model_name="enet_b0_8_best_afew",
    device="cpu"
)

def predict_emotion(face_crop):
    if face_crop is None or face_crop.size == 0:
        print("ERROR: Empty face crop")
        return "unknown", 0.0

    try:
        print("Face crop shape:", face_crop.shape)

        emotion, scores = emotion_model.predict_emotions(
            face_crop,
            logits=False
        )

        confidence = round(float(np.max(scores)) * 100, 2)

        print("HSEmotion result:", emotion, confidence)

        return str(emotion).lower(), confidence

    except Exception as e:
        print("HSEmotion ERROR:", repr(e))
        return "unknown", 0.0