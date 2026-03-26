import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
import pygame
import sys
import os

# ─── CONFIG ────────────────────────────────────────────────────────────────────
GAZE_DOWN_THRESHOLD = -0.002   # negative = looking down
MUSIC_PATH = "music.mp3"
CAMERA_INDEX = 0
MODEL_PATH = "face_landmarker.task"
# ───────────────────────────────────────────────────────────────────────────────

def get_vertical_gaze_offset(landmarks):
    try:
        left_iris_y  = landmarks[468].y
        left_top_y   = landmarks[159].y
        left_bot_y   = landmarks[145].y
        right_iris_y = landmarks[473].y
        right_top_y  = landmarks[386].y
        right_bot_y  = landmarks[374].y
        left_offset  = left_iris_y  - (left_top_y  + left_bot_y)  / 2
        right_offset = right_iris_y - (right_top_y + right_bot_y) / 2
        return (left_offset + right_offset) / 2
    except IndexError:
        return 0.0

def main():
    if not os.path.exists(MUSIC_PATH):
        print(f"[ERROR] Music file not found: {MUSIC_PATH}")
        sys.exit(1)

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        print("  -> Run the script once with internet to download it")
        sys.exit(1)

    pygame.mixer.init()
    pygame.mixer.music.load(MUSIC_PATH)
    pygame.mixer.music.set_volume(0.8)
    music_playing = False

    options = FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {CAMERA_INDEX}. Try CAMERA_INDEX = 1")
        sys.exit(1)

    print("[INFO] Running. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        gaze_offset = None
        status_text = "No face detected"
        status_color = (180, 180, 180)

        if result.face_landmarks:
            lm = result.face_landmarks[0]
            gaze_offset = get_vertical_gaze_offset(lm)
            looking_down = gaze_offset < GAZE_DOWN_THRESHOLD  # negative = down

            if looking_down and not music_playing:
                pygame.mixer.music.play(-1)
                music_playing = True
                print(f"[PLAY]  offset={gaze_offset:.4f}")
            elif not looking_down and music_playing:
                pygame.mixer.music.stop()
                music_playing = False
                print(f"[STOP]  offset={gaze_offset:.4f}")

            if looking_down:
                status_text  = "LOOKING DOWN  |  PLAYING"
                status_color = (0, 200, 80)
            else:
                status_text  = "LOOKING UP    |  PAUSED"
                status_color = (60, 140, 255)

            for idx in [468, 473]:
                pt = lm[idx]
                cx, cy = int(pt.x * w), int(pt.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 200), -1)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        cv2.putText(frame, "RockLook", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 80, 80), 2)
        cv2.putText(frame, status_text, (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1)
        if gaze_offset is not None:
            cv2.putText(frame, f"offset={gaze_offset:.4f}  thr={GAZE_DOWN_THRESHOLD}",
                        (w - 340, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        cv2.imshow("RockLook", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()
    pygame.mixer.quit()
    landmarker.close()
    print("[INFO] Exited cleanly.")

if __name__ == "__main__":
    main()
