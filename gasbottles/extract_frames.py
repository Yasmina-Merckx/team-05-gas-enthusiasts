"""
Extract evenly spread, non-duplicate frames from one or more videos for labeling in CVAT.

Usage (from the repo folder):
    python extract_frames.py videos/cam1.mp4 videos/cam2.mp4 videos/cam3.mp4 videos/cam4.mp4 --per-video 50
    python extract_frames.py "videos/*.mp4" --per-video 50 --out frames_to_label

Frames are saved as <out>/<video name>_f<frame number>.jpg, so you can always tell
which camera and moment a frame came from.

Near-duplicates are skipped: when the conveyor stands still, consecutive frames look
the same and teach the model nothing new.
"""
import argparse
import glob
import os

import cv2
import numpy as np


def small_gray(frame):
    """Tiny grayscale copy, used only to compare frames quickly."""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)


def extract(video_path, out_dir, per_video, min_diff):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  !! could not open {video_path}")
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    name = os.path.splitext(os.path.basename(video_path))[0]

    # Check 4x more candidate frames than we need, evenly spread over the video.
    # Save one, then wait at least `spacing` frames before the next one; a candidate that
    # looks almost the same as the last saved frame is skipped and the next one is tried.
    candidates = np.unique(np.linspace(0, total - 1, min(total, per_video * 4)).astype(int))
    spacing = total / per_video

    saved, last, skipped, next_allowed = 0, None, 0, 0
    for idx in candidates:
        if saved >= per_video:
            break
        if idx < next_allowed:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        g = small_gray(frame)
        if last is not None and float(np.mean(np.abs(g - last))) < min_diff:
            skipped += 1
            continue
        cv2.imwrite(os.path.join(out_dir, f"{name}_f{idx:06d}.jpg"), frame)
        last, saved, next_allowed = g, saved + 1, idx + spacing
    cap.release()
    print(f"  {name}: {saved} frames saved, {skipped} near-duplicates skipped "
          f"({total} frames, {total / fps:.0f} s)")
    return saved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="video files or glob patterns")
    ap.add_argument("--per-video", type=int, default=50, help="frames to keep per video (default 50)")
    ap.add_argument("--out", default="frames_to_label", help="output folder (default frames_to_label)")
    ap.add_argument("--min-diff", type=float, default=4.0,
                    help="minimum mean pixel difference to the previous saved frame (0-255, default 4)")
    args = ap.parse_args()

    paths = sorted({p for pattern in args.videos for p in (glob.glob(pattern) or [pattern])})
    os.makedirs(args.out, exist_ok=True)
    print(f"Extracting up to {args.per_video} frames from {len(paths)} video(s) into {args.out}/")
    total = sum(extract(p, args.out, args.per_video, args.min_diff) for p in paths)
    print(f"Done: {total} frames in {args.out}/")


if __name__ == "__main__":
    main()
