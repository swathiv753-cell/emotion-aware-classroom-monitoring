
import math
import cv2


# MediaPipe eye landmark indexes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Refined FaceMesh iris landmark indexes
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

EAR_THRESHOLD = 0.21
MIN_CLOSED_FRAMES = 2


class EyeDetector:
    def __init__(self):
        self.face_states = {}

    def calculate_ear(self, eye_points):
        if len(eye_points) != 6:
            return 0.0

        vertical_1 = math.dist(eye_points[1], eye_points[5])
        vertical_2 = math.dist(eye_points[2], eye_points[4])
        horizontal = math.dist(eye_points[0], eye_points[3])

        if horizontal == 0:
            return 0.0

        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    def process(self, face_id, landmarks, width, height):
        if face_id not in self.face_states:
            self.face_states[face_id] = {
                "blink_count": 0,
                "closed_frames": 0,
                "eyes_closed": False,
            }

        state = self.face_states[face_id]

        def get_points(indices):
            result = []

            for index in indices:
                if index >= len(landmarks):
                    continue

                landmark = landmarks[index]

                x = max(0, min(width - 1, int(landmark.x * width)))
                y = max(0, min(height - 1, int(landmark.y * height)))

                result.append([x, y])

            return result

        left_eye = get_points(LEFT_EYE)
        right_eye = get_points(RIGHT_EYE)

        left_iris = get_points(LEFT_IRIS)
        right_iris = get_points(RIGHT_IRIS)

        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        ear = (left_ear + right_ear) / 2.0

        # Blink detection
        if ear < EAR_THRESHOLD:
            state["closed_frames"] += 1
            eye_status = "Eyes Closed"
        else:
            eye_status = "Eyes Open"

            if (
                state["eyes_closed"]
                and state["closed_frames"] >= MIN_CLOSED_FRAMES
            ):
                state["blink_count"] += 1

            state["closed_frames"] = 0

        state["eyes_closed"] = ear < EAR_THRESHOLD

        return {
            "ear": round(float(ear), 3),
            "eye_status": eye_status,
            "blink_count": state["blink_count"],
            "eye_points": {
                "left_eye": left_eye,
                "right_eye": right_eye,
                "left_iris": left_iris,
                "right_iris": right_iris,
            },
        }

    @staticmethod
    def draw_eye_grid(frame, eye_data):
        """Draw eye contours and iris points on an OpenCV frame."""

        if not eye_data:
            return frame

        eye_points = eye_data.get("eye_points", {})

        for key in ("left_eye", "right_eye"):
            points = eye_points.get(key, [])

            if len(points) != 6:
                continue

            # Connect eye contour points
            for i in range(len(points)):
                p1 = tuple(points[i])
                p2 = tuple(points[(i + 1) % len(points)])

                cv2.line(frame, p1, p2, (0, 255, 0), 1)

            for point in points:
                cv2.circle(
                    frame, tuple(point), 3, (0, 255, 255), -1
                )

        for key in ("left_iris", "right_iris"):
            for point in eye_points.get(key, []):
                cv2.circle(
                    frame, tuple(point), 2, (255, 0, 255), -1
                )

        return frame

    def remove_face(self, face_id):
        self.face_states.pop(face_id, None)
