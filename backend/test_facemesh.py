
import cv2
import mediapipe as mp
import math
import time

# ---------------- CONFIGURATION ----------------

CAMERA_INDEX = 0

EAR_THRESHOLD = 0.21
DROWSY_SECONDS = 1.5
MIN_BLINK_SECONDS = 0.08
MAX_BLINK_SECONDS = 0.5

# Eye landmark points
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ---------------- MEDIAPIPE ----------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------------- CAMERA ----------------

def open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            # Warm up camera
            for _ in range(5):
                cap.read()

            ret, frame = cap.read()

            if ret and frame is not None:
                print("Camera started successfully!")
                return cap

        cap.release()

    return None


# ---------------- EAR CALCULATION ----------------

def calculate_ear(landmarks, eye_indices, width, height):
    points = []

    for index in eye_indices:
        landmark = landmarks[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    vertical_1 = math.dist(points[1], points[5])
    vertical_2 = math.dist(points[2], points[4])
    horizontal = math.dist(points[0], points[3])

    if horizontal == 0:
        return 0.0, points

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear, points


# ---------------- DRAW EYE GRID ----------------

def draw_eye_grid(frame, points, color):
    # Connect the six eye landmarks
    for i in range(len(points)):
        next_index = (i + 1) % len(points)

        cv2.line(
            frame,
            points[i],
            points[next_index],
            color,
            2
        )

    # Draw six landmark dots
    for point in points:
        cv2.circle(frame, point, 4, (0, 255, 255), -1)


# ---------------- MAIN PROGRAM ----------------

def main():

    global blink_count

    blink_count = 0
    closed_start_time = None
    eyes_were_closed = False

    cap = open_camera()

    if cap is None:
        print("ERROR: Camera could not be opened.")
        print("Close other camera applications and check Windows camera permissions.")
        return

    try:
        while True:

            ret, frame = cap.read()

            if not ret or frame is None:
                print("Could not read webcam frame.")
                break

            # Mirror camera
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = face_mesh.process(rgb_frame)

            status = "NO FACE DETECTED"
            color = (0, 0, 255)

            if results.multi_face_landmarks:

                face_landmarks = results.multi_face_landmarks[0]
                landmarks = face_landmarks.landmark

                # Calculate left and right EAR
                left_ear, left_points = calculate_ear(
                    landmarks,
                    LEFT_EYE,
                    width,
                    height
                )

                right_ear, right_points = calculate_ear(
                    landmarks,
                    RIGHT_EYE,
                    width,
                    height
                )

                average_ear = (left_ear + right_ear) / 2.0

                current_time = time.monotonic()

                # Check whether eyes are closed
                if average_ear < EAR_THRESHOLD:

                    if closed_start_time is None:
                        closed_start_time = current_time

                    closed_duration = current_time - closed_start_time

                    if closed_duration >= DROWSY_SECONDS:
                        status = "POSSIBLE DROWSINESS"
                        color = (0, 0, 255)
                    else:
                        status = "EYES CLOSING"
                        color = (0, 255, 255)

                    eyes_were_closed = True

                else:

                    # Count a blink when eyes reopen
                    if eyes_were_closed and closed_start_time is not None:

                        closed_duration = current_time - closed_start_time

                        if MIN_BLINK_SECONDS <= closed_duration <= MAX_BLINK_SECONDS:
                            blink_count += 1

                    closed_start_time = None
                    eyes_were_closed = False

                    status = "EYES OPEN"
                    color = (0, 255, 0)

                # Draw eye grids
                draw_eye_grid(frame, left_points, color)
                draw_eye_grid(frame, right_points, color)

                # Display EAR values
                cv2.putText(
                    frame,
                    f"Left EAR: {left_ear:.3f}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Right EAR: {right_ear:.3f}",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Average EAR: {average_ear:.3f}",
                    (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                if closed_start_time is not None:
                    closed_duration = current_time - closed_start_time
                else:
                    closed_duration = 0

                cv2.putText(
                    frame,
                    f"Closed: {closed_duration:.1f}s",
                    (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

            # Display status
            cv2.putText(
                frame,
                status,
                (20, height - 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Blink Count: {blink_count}",
                (20, height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("ClassVision - Eye Blink Detection", frame)

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()
        print("Camera closed.")


if __name__ == "__main__":
    main()
