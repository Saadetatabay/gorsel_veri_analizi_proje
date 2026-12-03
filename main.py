import math
import time
from array import array
from pathlib import Path

import cv2
import mediapipe as mp
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
NO_HAND_LABEL = "Elini kameraya goster"
FIST_LABEL = "Sessiz (yumruk)"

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

# Her akoru oluşturan üç notanın MIDI numarası.
CHORD_NOTES = {
    "Am": (57, 60, 64),
    "Bdim": (59, 62, 65),
    "C": (60, 64, 67),
    "Dm": (62, 65, 69),
    "Em": (64, 67, 71),
    "F": (65, 69, 72),
    "G": (67, 71, 74),
}

POSE_GUIDE = (
    ("Am", "Isaret"),
    ("Bdim", "Isaret + orta"),
    ("C", "Isaret + orta + yuzuk"),
    ("Dm", "Basparmak haric 4 parmak"),
    ("Em", "Bes parmak"),
    ("F", "Isaret + serce"),
    ("G", "Basparmak + isaret + serce"),
)


def make_chord_sound(notes, sample_rate):
    # Dalgalar iki saniyelik döngünün sonunda başlangıca dönsün.
    duration = 2
    frequencies = [
        round(440 * 2 ** ((note - 69) / 12) * duration) / duration
        for note in notes
    ]

    samples = array("h")
    for index in range(sample_rate * duration):
        time_seconds = index / sample_rate
        sample = sum(
            math.sin(math.tau * frequency * time_seconds)
            for frequency in frequencies
        )
        samples.append(int(2500 * sample))

    return pygame.mixer.Sound(buffer=samples.tobytes())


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


def open_fingers(hand, thumb_was_open):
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

    thumb_threshold = 0.10 if thumb_was_open else 0.20
    thumb_open = thumb_side > thumb_threshold

    fingers = []
    for base in (5, 9, 13, 17):
        middle_joint = hand[base + 1]
        tip = hand[base + 3]
        angle = joint_angle(hand[base], middle_joint, hand[base + 2])
        reach = distance(wrist, tip) - distance(wrist, middle_joint)
        fingers.append(angle > 140 and reach > 0.12 * palm_width)

    return (thumb_open, *fingers)


def draw_interface(frame, active_chord, pose_label, channel_status):
    screen = cv2.copyMakeBorder(
        cv2.resize(frame, (640, 480)),
        24, 24, 24, 312,
        cv2.BORDER_CONSTANT,
        value=(24, 21, 18),
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (242, 244, 246)
    muted = (175, 179, 188)
    accent = (167, 233, 116)
    panel = (42, 37, 32)

    def text(value, x, y, size, color=white, thickness=1):
        cv2.putText(
            screen, value, (x, y), font, size, color, thickness, cv2.LINE_AA
        )

    cv2.rectangle(screen, (688, 24), (951, 503), panel, -1)
    text("CALAN AKOR", 708, 57, 0.48, muted)
    text(active_chord or "--", 706, 108, 1.55, accent, 2)
    text("La minor" if active_chord else pose_label, 708, 137, 0.49, muted)

    cv2.line(screen, (708, 157), (931, 157), (78, 70, 64), 1)
    text("EL POZLARI", 708, 182, 0.47, muted)

    for index, (chord, gesture) in enumerate(POSE_GUIDE):
        top = 194 + index * 32
        selected = chord == active_chord

        if selected:
            cv2.rectangle(
                screen, (700, top), (939, top + 29), (63, 77, 48), -1
            )

        text(chord, 708, top + 20, 0.48, accent if selected else white)
        text(gesture, 763, top + 20, 0.35)

    text("Yumruk: sustur  |  Q: cikis", 708, 448, 0.42, muted)
    text(f"Ses kanali: {channel_status}", 708, 480, 0.42, muted)
    return screen


def main():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)

    try:
        if not camera.isOpened():
            raise SystemExit(
                "Kamera acilamadi. WSL'de /dev/video0 ve usbipd baglantisini kontrol et."
            )

        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        sample_rate = 44100
        pygame.mixer.init(frequency=sample_rate, size=-16, channels=1)
        chord_sounds = {
            chord: make_chord_sound(notes, sample_rate)
            for chord, notes in CHORD_NOTES.items()
        }
        chord_channel = pygame.mixer.Channel(0)
        playing_chord = None

        with vision.HandLandmarker.create_from_options(options) as tracker:
            last_timestamp_ms = -1
            stable_label = NO_HAND_LABEL
            pending_pose = None
            pending_since_ms = None
            thumb_was_open = False

            while True:
                success, frame = camera.read()
                if not success:
                    raise SystemExit("Kameradan görüntü alınamadı.")

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    time.monotonic_ns() // 1_000_000,
                )
                result = tracker.detect_for_video(image, timestamp_ms)
                last_timestamp_ms = timestamp_ms

                label = NO_HAND_LABEL
                if result.hand_world_landmarks:
                    hand = result.hand_world_landmarks[0]
                    fingers = open_fingers(hand, thumb_was_open)
                    thumb_was_open = fingers[0]

                    if not any(fingers):
                        label = FIST_LABEL
                    else:
                        label = CHORDS.get(fingers, "Poz eslesmedi")

                recognized = label in chord_sounds or label == FIST_LABEL
                candidate = label if recognized else None

                if pending_since_ms is None or candidate != pending_pose:
                    pending_pose = candidate
                    pending_since_ms = timestamp_ms

                hold_ms = 120 if recognized else 350
                if timestamp_ms - pending_since_ms >= hold_ms:
                    stable_label = label
                    if not result.hand_world_landmarks:
                        thumb_was_open = False

                next_chord = stable_label if stable_label in chord_sounds else None

                if next_chord is None:
                    if playing_chord is not None:
                        chord_channel.stop()
                elif next_chord != playing_chord or not chord_channel.get_busy():
                    chord_channel.play(chord_sounds[next_chord], loops=-1)

                playing_chord = next_chord
                channel_status = "aktif" if chord_channel.get_busy() else "bos"

                screen = draw_interface(frame, next_chord, stable_label, channel_status)
                cv2.imshow("Sanal Piyano", screen)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()