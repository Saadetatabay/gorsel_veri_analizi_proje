import time
from pathlib import Path
import math

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# Sıra: başparmak, işaret, orta, yüzük, serçe.
CHORDS = {
    (False, True, False, False, False): "Am",
    (False, True, True, False, False): "Bdim",
    (False, True, True, True, False): "C",
    (False, True, True, True, True): "Dm",
    (True, True, True, True, True): "Em",
    (False, True, False, False, True): "F",
    (True, True, False, False, True): "G",
}


def joint_angle(start, joint, end):
    first = (start.x - joint.x, start.y - joint.y, start.z - joint.z)
    second = (end.x - joint.x, end.y - joint.y, end.z - joint.z)
    length = math.hypot(*first) * math.hypot(*second)

    if length == 0:
        return 0.0

    cosine = sum(a * b for a, b in zip(first, second)) / length
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def distance(first, second):
    return math.dist(
        (first.x, first.y, first.z),
        (second.x, second.y, second.z),
    )


def open_fingers(hand):
    wrist = hand[0]
    index_base = hand[5]
    pinky_base = hand[17]
    thumb_tip = hand[4]
    palm_width = distance(index_base, pinky_base)

    if palm_width < 1e-6:
        return (False,) * 5

    # Başparmak ucunun avuç genişliği yönündeki konumu.
    thumb_side = (
        (thumb_tip.x - index_base.x) * (index_base.x - pinky_base.x)
        + (thumb_tip.y - index_base.y) * (index_base.y - pinky_base.y)
        + (thumb_tip.z - index_base.z) * (index_base.z - pinky_base.z)
    ) / palm_width**2
    thumb_open = thumb_side > 0.15

    fingers = []
    for base in (5, 9, 13, 17):
        middle_joint = hand[base + 1]
        tip = hand[base + 3]

        angle = joint_angle(hand[base], middle_joint, hand[base + 2])
        reach = distance(wrist, tip) - distance(wrist, middle_joint)
        fingers.append(angle > 140 and reach > 0.12 * palm_width)

    return (thumb_open, *fingers)

def main():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)

    try:
        if not camera.isOpened():
            raise SystemExit("Kamera açılamadı.")

        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        with vision.HandLandmarker.create_from_options(options) as tracker:
            last_timestamp_ms = -1
            stable_label = "Elini kameraya goster"
            pending_label = stable_label
            pending_since_ms = -1
            while True:
                success, frame = camera.read()
                if not success:
                    raise SystemExit("Kameradan görüntü alınamadı.")

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(last_timestamp_ms + 1, time.monotonic_ns() // 1_000_000)
                result = tracker.detect_for_video(image, timestamp_ms)
                last_timestamp_ms = timestamp_ms

                label = "Elini kameraya goster"
                finger_status = ""

                if result.hand_world_landmarks:
                    hand = result.hand_world_landmarks[0]
                    fingers = open_fingers(hand)

                    if not any(fingers):
                        label = "Sessiz (yumruk)"
                    else:
                        label = CHORDS.get(fingers, "Poz eslesmedi")

                    # 1 = açık, 0 = kapalı. Soldaki ilk rakam başparmak.
                    finger_status = "Parmaklar: " + " ".join(
                        "1" if is_open else "0" for is_open in fingers
                    )
                if label != pending_label:
                    pending_label = label
                    pending_since_ms = timestamp_ms
                elif timestamp_ms - pending_since_ms >= 120:
                    stable_label = pending_label
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (25, 25, 25), -1)
                cv2.putText(
                    frame, stable_label, (15, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                )
                cv2.putText(
                    frame, finger_status, (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
                )

                cv2.imshow("Sanal Piyano", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()