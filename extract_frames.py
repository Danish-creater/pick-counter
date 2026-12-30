"""Save frames with movement from videos, ready for labelling.
   python extract_frames.py videos/ frames/ --per-video 150"""
import argparse
from pathlib import Path
import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("videos"); p.add_argument("out")
p.add_argument("--per-video", type=int, default=150)
a = p.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
src = Path(a.videos)
files = [src] if src.is_file() else sorted(
    f for f in src.iterdir() if f.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
for f in files:
    cap, prev, motion = cv2.VideoCapture(str(f)), None, []
    while True:
        ok, img = cap.read()
        if not ok: break
        g = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY)
        motion.append(0 if prev is None else float(cv2.absdiff(g, prev).mean()))
        prev = g
    fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    if not motion:
        print(f"{f.name}: could not be read"); continue
    # Split into equal time slots; keep the frame with most movement in each.
    keep = {int(s[np.argmax([motion[i] for i in s])])
            for s in np.array_split(np.arange(len(motion)), min(a.per_video, len(motion)))}
    cap, i = cv2.VideoCapture(str(f)), 0
    while True:
        ok, img = cap.read()
        if not ok: break
        if i in keep: cv2.imwrite(f"{a.out}/{f.stem}_{i:06d}.jpg", img)
        i += 1
    cap.release()
    print(f"{f.name}: {len(keep)} frames saved, {fps:.0f} fps" +
          ("  WARNING: below 50 fps, fast hands may be missed" if fps < 50 else ""))
