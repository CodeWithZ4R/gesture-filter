[README.md](https://github.com/user-attachments/files/35967422/README.md)
# Gesture Filter

**Five live webcam effects you can perform with your hands.**

Gesture Filter is a real-time visual effects tool built with Python, OpenCV, MediaPipe, and NumPy. Your right hand selects the effect, your left fist confirms it, and your fingertips shape what happens on screen.

It started with an OpenCV exercise in drawing rectangles. Those rectangles became moving windows for red color grades, slow-shutter trails, and live ASCII. Eventually I could pinch one end of the webcam image and stretch it into a glitch ribbon.

<!-- To feature your demo here, upload a short recording or GIF to the repo, then add its link below the intro. -->

## Effects

| Right-hand pose | Effect | What you can do |
| --- | --- | --- |
| Index finger up | **Oxblood** | Move through a dark crimson, high-contrast window that follows your face and hands, with slow-shutter trails around it. |
| Peace sign | **Prism** | Stretch and tilt a folded false-color panel between your hands. The background drags while the prism uses the current frame. |
| Index, middle, and ring fingers up | **ASCII Film** | Shape a live colored ASCII window with both thumbs and index fingers over a grainy black-and-white feed. Rotate one edge to flip its glyphs. |
| Four fingers up, thumb tucked | **Tiles + Ghost** | Use both index fingers as diagonal corners. Pinch with both hands to lock the flickering tile region, release both pinches, then position and pinch again to lock a separate black-and-white motion-trail region. |
| Thumbs-up | **Glitch Ribbon** | Pinch with your left thumb and index finger to anchor the ribbon. Shape its other end with all five right fingertips. Faster movement increases the tearing and red/cyan fragments. |

## Run locally

You'll need Python and a webcam. Open a terminal in the folder containing `hand_gestures.py`.

### 1. Install dependencies

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python mediapipe numpy
```

### 2. Download the MediaPipe models

Save both files beside the Python script, keeping their filenames:

- [gesture_recognizer.task](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)
- [blaze_face_short_range.tflite](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range/resolve/main/blaze_face_short_range.tflite)

Your local folder should look like this:

```text
gesture-filter/
├── README.md
├── hand_gestures.py
├── gesture_recognizer.task
└── blaze_face_short_range.tflite
```

### 3. Launch the preview

```powershell
.\.venv\Scripts\python.exe hand_gestures.py
```

## Controls

1. Show a **right-hand pose** to select an effect.
2. **Close your left fist** to activate it. Open your fist and move your hands to perform the effect.
3. To return to the live feed, show the active effect's selection pose again, then **close and reopen your left fist**.

| Key | Action |
| --- | --- |
| **M** | Toggle the pastel gesture guide and tracking boxes for a clean preview. |
| **Q** | Close the preview and release the webcam. |

If your left and right hand labels are swapped, check the `SIDES` mapping near the top of `hand_gestures.py`. It reflects the handedness correction used on the original mirrored webcam setup.

## How it works

MediaPipe supplies hand landmarks and gesture predictions. The script also measures finger-joint angles for the custom three- and four-finger poses. OpenCV mirrors the feed and composites the effects using tracking boxes, fingertip polygons, and pixel masks. NumPy handles the color palettes, ASCII glyphs, and film grain.

The slow-shutter look blends the current frame with a fading history of earlier frames. That history creates the motion trails outside Oxblood and Prism and inside the locked ghost rectangle.

**Built by Zareen Farhat Hazarika.**
