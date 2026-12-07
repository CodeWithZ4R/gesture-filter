"""Gesture Filter: five live webcam effects. M toggles the guide, Q quits."""
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parent
HAND_MODEL = ROOT / "gesture_recognizer.task"
FACE_MODEL = ROOT / "blaze_face_short_range.tflite"
WINDOW = "Gesture Filter"
FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE = (255, 255, 255)
SIDES = {"Left": "Right", "Right": "Left"}  # Verified for your mirrored camera.
HAND_COLORS = {"Left": (255, 255, 0), "Right": (203, 105, 255)}
GESTURES = {
    "Closed_Fist": "Fist", "Open_Palm": "Open palm",
    "Pointing_Up": "Index finger up", "Thumb_Up": "Thumbs up",
    "Thumb_Down": "Thumbs down", "Victory": "Peace sign",
    "ILoveYou": "I love you sign", "None": "Unrecognized pose",
}
BUILT_IN_EFFECTS = {"Pointing_Up": 1, "Victory": 2, "Thumb_Up": 5}
EFFECTS = (
    ("Oxblood", "Index finger up", (199, 205, 246)),
    ("Prism", "Peace sign", (238, 224, 197)),
    ("ASCII Film", "Three fingers up", (233, 216, 240)),
    ("Tiles + Ghost", "Four fingers, thumb tucked", (215, 233, 205)),
    ("Glitch Ribbon", "Thumbs up", (207, 225, 250)),
)
CELL_W, CELL_H = 6, 9
TILE_SIZE = 28
TILE_INTERVAL = 0.055


def palette(stops, colors):
    return np.array([
        np.interp(np.arange(256), stops, channel)
        for channel in zip(*colors)
    ], dtype=np.uint8).T.copy()


RED_LUT = palette(
    [0, 45, 105, 175, 255],
    [(3, 2, 5), (7, 4, 17), (15, 9, 57), (27, 20, 117), (64, 62, 208)],
)
ASCII_LUT = palette(
    [0, 55, 105, 165, 220, 255],
    [(20, 12, 10), (96, 67, 39), (65, 69, 135), (86, 147, 224),
     (167, 201, 245), (229, 241, 255)],
)


def glyph_atlas():
    tiles = []
    for char in " .,:;i!lI1|/\\()tfjruvczXYUJCLQ0OZmwqpdbk#%@":
        tile = np.zeros((CELL_H, CELL_W), dtype=np.uint8)
        cv2.putText(tile, char, (0, 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.27, 255, 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.stack(sorted(tiles, key=lambda tile: tile.sum()))


def custom_effect(landmarks):
    points = np.array([(p.x, p.y, p.z) for p in landmarks])
    angles = []
    for base, joint, tip in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
        first, second = points[base] - points[joint], points[tip] - points[joint]
        length = np.linalg.norm(first) * np.linalg.norm(second)
        if length < 1e-8:
            return None
        angles.append(np.degrees(np.arccos(np.clip(first @ second / length, -1, 1))))

    if not all(angle >= 155 for angle in angles[:3]):
        return None
    if angles[3] <= 135:
        return 3

    palm = np.linalg.norm(points[9] - points[0])
    thumb = min(np.linalg.norm(points[4] - points[5]),
                np.linalg.norm(points[4] - points[9]))
    if angles[3] >= 155 and palm > 0 and thumb <= 0.75 * palm:
        return 4
    return None


def clamp_box(box, width, height):
    x1, y1, x2, y2 = box
    return (int(np.clip(x1, 0, width)), int(np.clip(y1, 0, height)),
            int(np.clip(x2, 0, width)), int(np.clip(y2, 0, height)))


def point_box(points, width, height):
    x1, y1 = points.min(axis=0) - 15
    x2, y2 = points.max(axis=0) + 16
    return clamp_box((x1, y1, x2, y2), width, height)


def face_box(detections, width, height):
    if not detections:
        return None
    face = max((item.bounding_box for item in detections),
               key=lambda box: box.width * box.height)
    box = clamp_box((face.origin_x, face.origin_y, face.origin_x + face.width,
                     face.origin_y + face.height), width, height)
    x1, y1, x2, y2 = box
    return box if x1 < x2 and y1 < y2 else None


def outline(frame, box, color=WHITE, thickness=1):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, thickness, cv2.LINE_AA)


def contrast(gray, midpoint, strength, offset):
    return np.clip((gray.astype(np.float32) - midpoint) * strength + offset,
                   0, 255).astype(np.uint8)


def shutter(source, history):
    if history is None or history.shape != source.shape:
        history = source.astype(np.float32)
    result = cv2.addWeighted(source, 0.48, cv2.convertScaleAbs(history), 0.52, 0)
    cv2.accumulateWeighted(source, history, 0.07)
    return result, history


def oxblood(frame, source, boxes):
    if not boxes:
        return
    height, width = frame.shape[:2]
    box = clamp_box((
        min(b[0] for b in boxes) - int(width * 0.08),
        min(b[1] for b in boxes) - int(height * 0.10),
        max(b[2] for b in boxes) + int(width * 0.08),
        max(b[3] for b in boxes) + int(height * 0.18),
    ), width, height)
    x1, y1, x2, y2 = box
    gray = cv2.cvtColor(source[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    frame[y1:y2, x1:x2] = RED_LUT[contrast(gray, 115, 1.35, 110)]
    outline(frame, box, (22, 20, 105))


def prism(frame, source, boxes):
    if not {"Left", "Right"} <= boxes.keys():
        return False
    left, right = sorted((boxes["Left"], boxes["Right"]), key=lambda b: b[0] + b[2])
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    left_x, right_x = (lx1 + lx2) // 2, (rx1 + rx2) // 2
    span = right_x - left_x
    if span < 24:
        return False
    top_y, bottom_y = (ly1 + ry1) // 2, (ly2 + ry2) // 2 - 1
    fold = min(span // 10, 30, max(0, (bottom_y - top_y - 2) // 2))
    middle_x = (left_x + right_x) // 2
    top, bottom = (middle_x, top_y + fold), (middle_x, bottom_y - fold)

    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    bands, edges = (gray // 32) * 32 + 15, cv2.Canny(gray, 65, 135) > 0
    panels = (
        ([(left_x, ly1), top, bottom, (left_x, ly2 - 1)], cv2.COLORMAP_TURBO),
        ([top, (right_x, ry1), (right_x, ry2 - 1), bottom], cv2.COLORMAP_HSV),
    )
    polygons = []
    for corners, colormap in panels:
        polygon = np.array(corners, dtype=np.int32)
        polygons.append(polygon)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, 255)
        colored = cv2.applyColorMap(bands, colormap)
        colored[edges] = (225, 255, 100)
        cv2.copyTo(cv2.addWeighted(source, 0.20, colored, 0.80, 0), mask, frame)

    cv2.polylines(frame, polygons, True, (210, 255, 170), 1, cv2.LINE_AA)
    return True


def ascii_panels(hands):
    if not {"Left", "Right"} <= hands.keys():
        return []
    sides = [(hands[hand][8], hands[hand][4]) for hand in ("Left", "Right")]
    sides.sort(key=lambda side: side[0][0] + side[1][0])
    if sides[1][0][0] + sides[1][1][0] - sides[0][0][0] - sides[0][1][0] < 48:
        return []

    left_top, left_bottom = sorted(sides[0], key=lambda p: p[1])
    right_top, right_bottom = sorted(sides[1], key=lambda p: p[1])
    top, bottom = (left_top + right_top) // 2, (left_bottom + right_bottom) // 2
    panels = []
    for index, thumb in sides:
        flipped = bool(thumb[1] < index[1])
        corners = [index, (top + bottom) // 2, thumb] if flipped else [
            index, top, bottom, thumb
        ]
        polygon = np.array(corners, dtype=np.int32)
        if cv2.contourArea(polygon) >= 40:
            panels.append((polygon, flipped))
    return panels


def ascii_image(frame, atlas, flipped):
    height, width = frame.shape[:2]
    rows, cols = (height + CELL_H - 1) // CELL_H, (width + CELL_W - 1) // CELL_W
    padded = cv2.copyMakeBorder(frame, 0, rows * CELL_H - height, 0,
                                cols * CELL_W - width, cv2.BORDER_REPLICATE)
    samples = cv2.resize(padded, (cols, rows), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(samples, cv2.COLOR_BGR2GRAY)
    brightness = np.clip((gray.astype(np.float32) - 14) * 1.17, 0, 255)
    indices = (brightness * (len(atlas) - 1) / 255).astype(np.intp)
    tiles = atlas[indices]
    if flipped:
        tiles = tiles[:, :, ::-1, :]
    ink_color = (ASCII_LUT[brightness.astype(np.uint8)].astype(np.uint16) * 4
                 + samples.astype(np.uint16)) // 5
    ink = (tiles.astype(np.uint16)[..., None] * ink_color[:, :, None, None, :]
           // 255 + 6).astype(np.uint8)
    return ink.transpose(0, 2, 1, 3, 4).reshape(
        rows * CELL_H, cols * CELL_W, 3
    )[:height, :width]


def ascii_film(frame, hands, atlas, rng):
    panels = ascii_panels(hands)
    images = {flipped: ascii_image(frame, atlas, flipped)
              for flipped in {flip for _, flip in panels}}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grain = rng.standard_normal(gray.shape, dtype=np.float32) * 3.2
    film = np.clip((gray - 118) * 1.32 + 113 + grain, 0, 255).astype(np.uint8)
    frame[:] = cv2.cvtColor(film, cv2.COLOR_GRAY2BGR)

    for polygon, flipped in panels:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        cv2.copyTo(images[flipped], mask, frame)
    return bool(panels)


def is_pinching(points, was_pinching):
    palm = np.linalg.norm(points[9] - points[0])
    gap = np.linalg.norm(points[8] - points[4])
    return palm > 0 and gap < palm * (0.45 if was_pinching else 0.32)


def index_rectangle(hands, width, height):
    if not {"Left", "Right"} <= hands.keys():
        return None
    left, right = hands["Left"][8], hands["Right"][8]
    x1, y1 = np.minimum(left, right)
    x2, y2 = np.maximum(left, right) + 1
    box = clamp_box((x1, y1, x2, y2), width, height)
    return box if box[2] - box[0] >= 24 and box[3] - box[1] >= 24 else None


class TilesAndGhost:
    def __init__(self):
        self.tile_box = None
        self.ghost_box = None
        self.tiles = None
        self.next_change = 0.0
        self.history = None
        self.pinches = {"Left": False, "Right": False}
        self.ready = False

    def draw(self, frame, hands, now, rng):
        height, width = frame.shape[:2]
        preview = index_rectangle(hands, width, height)

        if self.ghost_box is None and {"Left", "Right"} <= hands.keys():
            for hand in self.pinches:
                self.pinches[hand] = is_pinching(hands[hand], self.pinches[hand])
            if not any(self.pinches.values()):
                self.ready = True
            if self.ready and all(self.pinches.values()) and preview is not None:
                self.ready = False
                if self.tile_box is None:
                    self.tile_box = preview
                    x1, y1, x2, y2 = preview
                    self.tiles = np.zeros((
                        (y2 - y1 + TILE_SIZE - 1) // TILE_SIZE,
                        (x2 - x1 + TILE_SIZE - 1) // TILE_SIZE,
                    ), dtype=np.uint8)
                    self.next_change = now
                else:
                    self.ghost_box = preview

        if self.tile_box is None:
            if preview is not None:
                outline(frame, preview)
            return "Stretch the tile box, then pinch both hands"

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ghost, self.history = shutter(contrast(gray, 118, 1.55, 112), self.history)
        self.draw_tiles(frame, now, rng)

        ghost_box = self.ghost_box if self.ghost_box is not None else preview
        if ghost_box is not None:
            x1, y1, x2, y2 = ghost_box
            frame[y1:y2, x1:x2] = cv2.cvtColor(ghost[y1:y2, x1:x2], cv2.COLOR_GRAY2BGR)
            outline(frame, ghost_box)

        if self.ghost_box is not None:
            return "Both regions locked"
        if not self.ready:
            return "Release both pinches to set the ghost box"
        return "Stretch the ghost box, then pinch both hands"

    def draw_tiles(self, frame, now, rng):
        if now >= self.next_change:
            index = int(rng.integers(self.tiles.size))
            self.tiles.flat[index] ^= 1
            self.next_change = now + TILE_INTERVAL

        x1, y1, x2, y2 = self.tile_box
        mask = self.tiles.repeat(TILE_SIZE, axis=0).repeat(TILE_SIZE, axis=1)
        region = frame[y1:y2, x1:x2]
        region[mask[: y2 - y1, : x2 - x1] != 0] = WHITE

        for x in range(x1 + TILE_SIZE, x2, TILE_SIZE):
            cv2.line(frame, (x, y1), (x, y2 - 1), (208, 208, 208), 1)
        for y in range(y1 + TILE_SIZE, y2, TILE_SIZE):
            cv2.line(frame, (x1, y), (x2 - 1, y), (208, 208, 208), 1)
        outline(frame, self.tile_box)


class GlitchRibbon:
    def __init__(self):
        self.frames = deque(maxlen=5)
        self.pinching = False
        self.previous_pose = None
        self.previous_time = None
        self.last_layer = None
        self.opacity = 0.0

    def draw(self, frame, hands, now, rng):
        self.frames.append(frame.copy())
        elapsed = 1 / 30 if self.previous_time is None else min(now - self.previous_time, 0.1)
        self.previous_time = now

        if "Left" in hands:
            self.pinching = is_pinching(hands["Left"], self.pinching)
        else:
            self.pinching = False

        if self.pinching and "Right" in hands:
            left = hands["Left"]
            anchor = (left[4] + left[8]) / 2
            tips = hands["Right"][[4, 8, 12, 16, 20]].astype(np.float32)
            pose = np.vstack((anchor, tips))
            motion = 0.0
            if self.previous_pose is not None:
                displacement = np.linalg.norm(pose - self.previous_pose, axis=1).mean()
                motion = float(np.clip(displacement / max(elapsed, 0.01) / 700, 0, 1))
            self.previous_pose = pose
            self.last_layer = self.render(frame, anchor, tips, motion, rng)
            self.opacity = 1.0
        else:
            self.previous_pose = None
            self.opacity = max(0.0, self.opacity - elapsed / 0.18)

        if self.last_layer is not None and self.opacity > 0:
            ribbon, mask = self.last_layer
            if ribbon.shape == frame.shape:
                if self.opacity < 1:
                    ribbon = cv2.addWeighted(frame, 1 - self.opacity, ribbon, self.opacity, 0)
                cv2.copyTo(ribbon, mask, frame)

        if not self.pinching:
            return "Pinch with your left hand to grab the ribbon"
        if "Right" not in hands or self.last_layer is None:
            return "Spread the ribbon with your right fingertips"
        return "Left pinch anchors  /  Right fingers shape the ribbon"

    def render(self, frame, anchor, tips, motion, rng):
        height, width = frame.shape[:2]
        center = tips.mean(axis=0)
        direction = center - anchor
        length = np.linalg.norm(direction)
        if length < 24:
            return None

        axis = direction / length
        normal = np.array([-axis[1], axis[0]])
        ordered = tips[np.argsort((tips - center) @ normal)]
        # Anatomical thumb-to-pinky orientation determines which face is blue.
        flipped = (tips[-1] - tips[0]) @ normal < 0

        layer = np.zeros_like(frame)
        mask = np.zeros((height, width), dtype=np.uint8)
        yy, xx = np.indices((height, width), dtype=np.float32)
        along = (xx - anchor[0]) * axis[0] + (yy - anchor[1]) * axis[1]
        across = (xx - anchor[0]) * normal[0] + (yy - anchor[1]) * normal[1]
        # Stretch detail along the ribbon, and shift short horizontal bands.
        shift = np.zeros((height, 1), dtype=np.float32)
        for _ in range(3 + int(motion * 10)):
            row = int(rng.integers(height))
            end = min(height, row + int(rng.integers(2, 9)))
            shift[row:end] = rng.uniform(-1, 1) * (6 + motion * 44)
        map_x = (anchor[0] + axis[0] * along * 0.66 + normal[0] * across * 0.95
                 + shift).astype(np.float32)
        map_y = (anchor[1] + axis[1] * along * 0.66 + normal[1] * across * 0.95
                 ).astype(np.float32)
        for index in range(len(ordered) - 1):
            polygon = np.array([anchor, ordered[index], ordered[index + 1]], dtype=np.int32)
            if cv2.contourArea(polygon) < 8:
                continue
            strip_mask = np.zeros_like(mask)
            cv2.fillConvexPoly(strip_mask, polygon, 255)
            cv2.bitwise_or(mask, strip_mask, dst=mask)
            blue = index >= 2 if flipped else index < 2
            layer[strip_mask != 0] = (150, 55, 13) if blue else (243, 247, 255)

        live = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
        earlier = self.frames[0]
        if earlier.shape == frame.shape:
            old = cv2.remap(earlier, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
            for row in np.flatnonzero(shift[:, 0] != 0)[::2]:
                live[row] = old[row]
        layer = cv2.addWeighted(layer, 0.73, live, 0.27, 0)

        # Chromatic tears are constrained to the ribbon plus a narrow fringe.
        fringe = cv2.dilate(mask, np.ones((3, 9), dtype=np.uint8))
        for _ in range(5 + int(motion * 22)):
            tip = ordered[int(rng.integers(len(ordered)))]
            fraction = rng.uniform(0.28, 1.06)
            x, y = (anchor + (tip - anchor) * fraction).astype(int)
            x += int(rng.integers(-7, 8))
            y += int(rng.integers(-5, 6))
            x1, y1, x2, y2 = clamp_box(
                (x, y, x + int(rng.integers(4, 12 + int(motion * 25))), y + 2),
                width, height,
            )
            if x1 >= x2 or y1 >= y2:
                continue
            pixels = fringe[y1:y2, x1:x2] != 0
            color = (255, 235, 34) if rng.integers(2) else (50, 30, 247)
            layer[y1:y2, x1:x2][pixels] = color
            mask[y1:y2, x1:x2][pixels] = 255

        return layer, mask


def draw_hand(frame, box, label, color):
    outline(frame, box, color, 2)
    x, y = box[:2]
    (text_width, _), _ = cv2.getTextSize(label, FONT, 0.47, 1)
    x = max(0, min(x, frame.shape[1] - text_width - 3))
    y = y - 7 if y >= 23 else y + 17
    cv2.putText(frame, label, (x, y), FONT, 0.47, color, 1, cv2.LINE_AA)


def text(image, value, position, scale=0.48, color=(59, 48, 48), weight=1):
    cv2.putText(image, value, position, FONT, scale, color, weight, cv2.LINE_AA)


def wrap_lines(value, max_width, scale):
    lines = []
    line = ""
    for word in value.split():
        candidate = f"{line} {word}" if line else word
        if line and cv2.getTextSize(candidate, FONT, scale, 1)[0][0] > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def present(frame, active, selected, status, show_menu):
    if not show_menu:
        return frame

    # Use a dedicated sidebar so the controls stay clear of the camera image.
    height = 540
    width = max(1, round(frame.shape[1] * height / frame.shape[0]))
    video = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    sidebar = np.full((height, 296, 3), (249, 245, 248), dtype=np.uint8)
    text(sidebar, "Gesture Filter", (22, 39), 0.92)
    text(sidebar, "Select with your right hand", (23, 63), 0.47, (107, 92, 100))

    for number, (name, pose, color) in enumerate(EFFECTS, start=1):
        y = 82 + (number - 1) * 52
        cv2.rectangle(sidebar, (20, y), (275, y + 44), color, cv2.FILLED)
        cv2.rectangle(sidebar, (20, y), (23, y + 44), (126, 103, 150), cv2.FILLED)
        text(sidebar, str(number), (34, y + 27), 0.50)
        text(sidebar, name, (61, y + 18), 0.52)
        text(sidebar, pose, (61, y + 35), 0.41, (91, 76, 86))
        if number in (active, selected):
            marker = "READY" if number == selected else "LIVE"
            text(sidebar, marker, (223, y + 19), 0.34, (94, 62, 119))

    cv2.line(sidebar, (22, 349), (274, 349), (224, 215, 227), 1)
    text(sidebar, "Left fist confirms", (23, 372), 0.51)
    text(sidebar, "Repeat pose, close and open to stop", (23, 392), 0.39)
    text(sidebar, "M  Hide guide     Q  Quit", (23, 421), 0.46)

    cv2.rectangle(sidebar, (20, 438), (275, 519), (236, 228, 242), cv2.FILLED)
    text(sidebar, "STATUS", (32, 457), 0.36, (110, 78, 117))
    for index, line in enumerate(wrap_lines(status, 231, 0.45)[:3]):
        text(sidebar, line, (32, 475 + index * 16), 0.45)

    return np.hstack((video, sidebar))


def main():
    for model in (HAND_MODEL, FACE_MODEL):
        if not model.is_file():
            print(f"Missing {model.name}. Put it beside this script.")
            return

    hand_options = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    face_options = vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
    )

    rng = np.random.default_rng()
    atlas = glyph_atlas()
    selected = active = previous_active = previous_right = None
    shutter_history = layout = ribbon = None
    left_was_fist = stop_on_release = False
    last_timestamp = -1
    show_menu = True

    with (
        vision.GestureRecognizer.create_from_options(hand_options) as recognizer,
        vision.FaceDetector.create_from_options(face_options) as detector,
    ):
        camera = cv2.VideoCapture(0)
        try:
            if not camera.isOpened():
                print("Could not open the webcam.")
                return

            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW, 1016, 540)

            while True:
                success, frame = camera.read()
                if not success:
                    print("Could not read a frame from the webcam.")
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                clock = time.monotonic_ns()
                now = clock / 1_000_000_000
                last_timestamp = max(clock // 1_000_000, last_timestamp + 1)
                result = recognizer.recognize_for_video(image, last_timestamp)

                hands, boxes, overlays = {}, {}, []
                left_visible = left_fist = False
                right_effect = None

                for index, (labels, landmarks) in enumerate(
                    zip(result.handedness, result.hand_landmarks)
                ):
                    if not labels:
                        continue
                    reported = labels[0].category_name
                    hand = SIDES.get(reported, reported)
                    gestures = result.gestures[index] if index < len(result.gestures) else []
                    gesture = gestures[0].category_name if gestures else "None"
                    action = GESTURES.get(gesture, gesture)

                    if hand == "Left":
                        left_visible = True
                        left_fist = gesture == "Closed_Fist"
                    elif hand == "Right":
                        custom = None
                        if index < len(result.hand_world_landmarks):
                            custom = custom_effect(result.hand_world_landmarks[index])
                        right_effect = custom or BUILT_IN_EFFECTS.get(gesture)
                        if custom is not None:
                            action = EFFECTS[custom - 1][1]

                    points = np.array([(p.x * width, p.y * height) for p in landmarks],
                                      dtype=np.int32)
                    box = point_box(points, width, height)
                    x1, y1, x2, y2 = box
                    if x1 < x2 and y1 < y2:
                        hands[hand] = points
                        boxes[hand] = box
                        overlays.append((box, f"{hand}: {action}", HAND_COLORS.get(hand, WHITE)))

                if right_effect is not None and right_effect != previous_right and not stop_on_release:
                    selected = right_effect
                previous_right = right_effect

                if left_visible:
                    if left_fist and not left_was_fist and selected is not None:
                        if selected == active:
                            stop_on_release = True
                        else:
                            active = selected
                        selected = None
                    elif left_was_fist and not left_fist and stop_on_release:
                        active = None
                        stop_on_release = False
                    left_was_fist = left_fist

                if active != previous_active:
                    shutter_history = None
                    layout = TilesAndGhost() if active == 4 else None
                    ribbon = GlitchRibbon() if active == 5 else None
                    previous_active = active

                status = "Show a right-hand pose to select an effect"
                source = frame
                if active in (1, 2):
                    frame, shutter_history = shutter(source, shutter_history)

                if active == 1:
                    tracked = list(boxes.values())
                    face = face_box(detector.detect_for_video(image, last_timestamp).detections,
                                    width, height)
                    if face is not None:
                        tracked.append(face)
                    oxblood(frame, source, tracked)
                    status = "Oxblood active"
                elif active == 2:
                    visible = prism(frame, source, boxes)
                    status = "Prism active" if visible else "Show both hands apart"
                elif active == 3:
                    visible = ascii_film(frame, hands, atlas, rng)
                    status = "ASCII Film active" if visible else "Spread both thumbs and index fingers"
                elif active == 4:
                    status = layout.draw(frame, hands, now, rng)
                elif active == 5:
                    status = ribbon.draw(frame, hands, now, rng)

                if stop_on_release:
                    status = "Open your left fist to return to the live feed"
                elif selected is not None:
                    name = EFFECTS[selected - 1][0]
                    status = (f"Close and open your left fist to stop {name}"
                              if selected == active else f"{name} selected. Make a left fist.")

                if show_menu:
                    for box, label, color in overlays:
                        draw_hand(frame, box, label, color)

                cv2.imshow(WINDOW, present(frame, active, selected, status, show_menu))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    show_menu = not show_menu
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
