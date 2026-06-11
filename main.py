import cv2
import time
import os
import sys

# Make sure src is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.detector import HandDetector
from src.overlay_utils import load_gif_frames

# ── Load GIF frames ──────────────────────────────────────────────
BASE = os.path.dirname(__file__)
frames_cat  = load_gif_frames(os.path.join(BASE, "assets", "cat_animation.gif"),  scale=2.5)
frames_nick = load_gif_frames(os.path.join(BASE, "assets", "nick_animation.gif"), scale=1.0)

print(f"Cat frames: {len(frames_cat)}  |  Nick frames: {len(frames_nick)}")

# ── State ────────────────────────────────────────────────────────
cat_idx   = 0
nick_idx  = 0
prev_positions = [None, None]   # previous (cx, cy) per hand slot

last_move_time   = 0.0
windows_visible  = False

MOVE_THRESHOLD   = 12     # pixels of movement to count as motion
SHOW_DURATION    = 0.6    # seconds windows stay open after last movement
CAT_STEP         = 1      # frames to advance cat per movement tick
NICK_STEP        = 2      # frames to advance nick per movement tick

# ── Camera ───────────────────────────────────────────────────────
detector = HandDetector(sensitivity=20)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    sys.exit(1)

print("Running — move your hands! Press Q to quit.")

while True:
    ok, img = cap.read()
    if not ok:
        print("Camera read failed.")
        break

    img = cv2.flip(img, 1)
    img = detector.find_hands(img, draw=True)

    positions = detector.get_positions()   # up to 2 (cx,cy) tuples
    moved = False

    for i, pos in enumerate(positions[:2]):
        cx, cy = pos
        if prev_positions[i] is not None:
            dx = abs(cx - prev_positions[i][0])
            dy = abs(cy - prev_positions[i][1])
            if dx > MOVE_THRESHOLD or dy > MOVE_THRESHOLD:
                # Advance animations
                cat_idx  = (cat_idx  + CAT_STEP)  % len(frames_cat)
                nick_idx = (nick_idx + NICK_STEP) % len(frames_nick)
                moved = True
        prev_positions[i] = (cx, cy)

    # Reset stale prev positions when fewer hands visible
    for i in range(len(positions), 2):
        prev_positions[i] = None

    if moved:
        last_move_time = time.time()

    # ── Show / hide animation windows ────────────────────────────
    if time.time() - last_move_time < SHOW_DURATION:
        if not windows_visible:
            cv2.namedWindow("Scuba Cat",  cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow("Nick Wilde", cv2.WINDOW_AUTOSIZE)
            windows_visible = True
        cv2.imshow("Scuba Cat",  frames_cat[cat_idx])
        cv2.imshow("Nick Wilde", frames_nick[nick_idx])
    else:
        if windows_visible:
            cv2.destroyWindow("Scuba Cat")
            cv2.destroyWindow("Nick Wilde")
            windows_visible = False

    cv2.imshow("Camera", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
