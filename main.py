import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
INDEX_FINGER_TIP = 8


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

                if result.hand_landmarks:
                    tip = result.hand_landmarks[0][INDEX_FINGER_TIP]
                    height, width = frame.shape[:2]

                    # MediaPipe koordinatlarını görüntüdeki piksel konumuna çevir.
                    x = int(tip.x * width)
                    y = int(tip.y * height)
                    cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

                cv2.imshow("Sanal Piyano", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()