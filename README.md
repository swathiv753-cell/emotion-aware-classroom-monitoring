# ClassVision – AI-Based Classroom Attention and Emotion Analysis

## Project Overview
ClassVision is an AI-powered classroom monitoring system that uses computer vision and deep learning to analyze student attention, facial expressions, and classroom engagement.

It processes classroom images and videos to detect people and visible faces, recognize facial emotions, and estimate attention using head orientation, eye-related features, and movement.

## Key Features
- Person detection using YOLO.
- Face visibility detection.
- Facial emotion recognition.
- Head-turn and orientation analysis.
- Eye blink detection.
- Student attention estimation.
- Classroom engagement analysis.
- Image and video analysis.

## Technologies Used
- Python
- FastAPI
- OpenCV
- YOLO
- MediaPipe Face Mesh
- DeepFace
- TensorFlow / Keras
- React.js

## Project Structure
```text
EmotionAwareAndBehaviorAnalysis/
├── backend/
│   ├── main.py
│   ├── class_monitor.py
│   ├── emotion.py
│   ├── emotion_detector.py
│   ├── emotion_model.py
│   ├── eye_blink_detection.py
│   ├── head_turn_prediction.py
│   ├── person_detection.py
│   ├── person_facevisiblity.py
│   └── requirements.txt
├── README.md
└── .gitignore
```

## Backend Setup

### Clone the repository
```bash
git clone https://github.com/Diksuchi/EmotionAwareAndBehaviorAnalysis.git
cd EmotionAwareAndBehaviorAnalysis
```

### Install dependencies
```bash
pip install -r backend/requirements.txt
```

### Run the backend
```bash
cd backend
uvicorn main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

## Project Status
Under development.
