import cv2
import numpy as np
from PIL import Image, ImageSequence

def load_gif_frames(gif_path, scale=1.0):
    gif = Image.open(gif_path)
    frames = []
    w, h = gif.size
    new_w = int(w * scale)
    new_h = int(h * scale)

    for frame in ImageSequence.Iterator(gif):
        rgba = frame.convert("RGBA")
        rgb = rgba.convert("RGB")
        if scale != 1.0:
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        frame_cv = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        frames.append(frame_cv)

    if not frames:
        raise ValueError(f"No frames found in {gif_path}")

    return frames
