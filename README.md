# RockLook 🎸👀

> Look down → rock plays. Look up → silence. That's it.

## What it does

Uses your webcam + MediaPipe FaceMesh to track iris position in real time.
When your gaze drops below a threshold, music starts.
When you look back up, it stops.

**Hardware concept:** Gaze (sensor) → threshold comparison → music (actuator).
This mirrors a tilt sensor triggering a relay — same logic, different medium.

---

## Setup

**Requirements:** Python 3.10+

```bash
# 1. Clone / download the project
cd rocklook

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add a music file
# Copy any .mp3 into the project folder and name it music.mp3
# (or pass --music <path> at runtime)

# 4. Run
python rocklook.py
```

---

## Usage

```bash
python rocklook.py                          # defaults
python rocklook.py --music song.mp3         # custom music file
python rocklook.py --camera 1               # if camera 0 doesn't work
python rocklook.py --threshold 0.02         # adjust gaze sensitivity
```

Press **Q** to quit.

---

## How the gaze detection works

MediaPipe FaceMesh with `refine_landmarks=True` gives you 478 landmarks,
including iris centers (468 = left, 473 = right).

The script measures the vertical offset of each iris relative to
the midpoint between its upper and lower eyelid:

```
offset = iris_y - (top_eyelid_y + bottom_eyelid_y) / 2
```

Positive offset → iris is lower than center → looking down.
Average both eyes, compare to threshold.

---

## Tuning

| Situation | Fix |
|---|---|
| Triggers too easily | Increase `--threshold` (e.g. `0.025`) |
| Doesn't trigger enough | Decrease `--threshold` (e.g. `0.008`) |
| Webcam not found | Try `--camera 1` |
| MediaPipe install fails | Confirm Python 3.10+ with `python --version` |
| No audio | Confirm pygame installed and .mp3 path is correct |

---

## Demo

Webcam feed runs in a window with a live HUD showing:
- Current status (LOOKING DOWN / LOOKING UP)
- Music state (PLAYING / PAUSED)
- Live gaze offset value + threshold

---

## Project structure

```
rocklook/
├── rocklook.py        # main script
├── requirements.txt
├── README.md
└── music.mp3          # your music file (not included)
```

---

## Tech stack

- **OpenCV** — webcam capture + display
- **MediaPipe FaceMesh** — iris landmark detection
- **pygame.mixer** — audio playback
