"""
Visual check of a camera offset: puts the front frame next to the other camera's frame
at each candidate offset, for a few moments in the video. Look at which offset shows
the same bottle at the spot as the front camera.

Offsets use the check_sync.py convention: other_time = front_time + offset.

Usage:
    python sync_frames.py D:\\14_32\\14_32_front_cropped.mp4 D:\\14_32\\14_32_back_left_cropped.mp4 ^
        --offsets -3.78 -0.65 --times 60 120 180 240 --out sync_14_32_back_left.jpg
"""
import argparse

import cv2
import numpy as np


def frame_at(cap, t, w):
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t * fps))))
    ok, fr = cap.read()
    if not ok:
        fr = np.zeros((int(w * 9 / 16), w, 3), np.uint8)
    return cv2.resize(fr, (w, int(w * fr.shape[0] / fr.shape[1])))


def tag(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("front")
    ap.add_argument("other")
    ap.add_argument("--offsets", type=float, nargs="+", required=True)
    ap.add_argument("--times", type=float, nargs="+", default=[60, 120, 180, 240])
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--out", default="sync_check.jpg")
    a = ap.parse_args()

    cf, co = cv2.VideoCapture(a.front), cv2.VideoCapture(a.other)
    rows = []
    for t in a.times:
        tiles = [tag(frame_at(cf, t, a.width), f"front  t={t:.0f}s")]
        for off in a.offsets:
            tiles.append(tag(frame_at(co, t + off, a.width), f"other  offset {off:+.2f}s"))
        h = min(x.shape[0] for x in tiles)
        rows.append(np.hstack([x[:h] for x in tiles]))
    w = min(r.shape[1] for r in rows)
    cv2.imwrite(a.out, np.vstack([r[:, :w] for r in rows]))
    print(f"Saved {a.out}: each row = one moment; columns = front, then the other camera at each offset")


if __name__ == "__main__":
    main()