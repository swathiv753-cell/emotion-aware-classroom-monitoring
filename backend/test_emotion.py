
import cv2
from emotion_model import emotion_model

image = cv2.imread("test_face.jpg")

if image is None:
    print("Image not found. Put test_face.jpg inside backend.")
else:
    # Detect faces using OpenCV
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        print("No faces detected.")
    else:
        for index, (x, y, w, h) in enumerate(faces, start=1):
            face_crop = image[y:y+h, x:x+w]

            # HSEmotion expects RGB
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

            emotion, scores = emotion_model.predict_emotions(
                face_rgb,
                logits=False
            )

            print(f"\nFace {index}")
            print("Predicted emotion:", emotion)
            print("All emotion scores:")

            for score_index, score in enumerate(scores):
                label = emotion_model.idx_to_class[score_index]
                print(f"{label}: {float(score) * 100:.2f}%")
