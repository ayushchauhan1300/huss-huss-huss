import cv2
import mediapipe as mp
import math
import time
import subprocess
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Separate tracking for left and right hands
previous_positions = {}
previous_times = {}

# We can adjust this later
HUSS_THRESHOLD = 1500

last_sound_time = 0
SOUND_COOLDOWN = 2

last_huss_time = 0
HUSS_DISPLAY_TIME = 1.0

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    huss_detected = False

    if results.multi_hand_landmarks:

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Identify Left / Right hand
            hand_name = results.multi_handedness[i].classification[0].label

            wrist = hand_landmarks.landmark[0]

            x = int(wrist.x * width)
            y = int(wrist.y * height)

            current_time = time.time()
            speed = 0

            if hand_name in previous_positions:

                old_x, old_y = previous_positions[hand_name]

                dx = x - old_x
                dy = y - old_y

                distance = math.sqrt(dx * dx + dy * dy)

                dt = current_time - previous_times[hand_name]

                if dt > 0:
                    speed = distance / dt

            previous_positions[hand_name] = (x, y)
            previous_times[hand_name] = current_time

            # Wrist marker
            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 255, 255),
                -1
            )

            # Show individual hand speed
            cv2.putText(
                frame,
                f"{hand_name}: {int(speed)}",
                (x + 15, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # HUSS trigger
            if speed > HUSS_THRESHOLD:
                huss_detected = True
                last_huss_time = time.time()

                if time.time() - last_sound_time > SOUND_COOLDOWN:
                    subprocess.Popen(["afplay", "huss.mp3"])
                    last_sound_time = time.time()

    if time.time() - last_huss_time < HUSS_DISPLAY_TIME:

        cv2.putText(
            frame,
            "HUSS DETECTED!",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.7,
            (0, 0, 255),
            4
        )

        cv2.rectangle(
            frame,
            (10, 10),
            (width - 10, height - 10),
            (0, 0, 255),
            8
        )

    else:

        cv2.putText(
            frame,
            "Monitoring...",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("HUSS Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()