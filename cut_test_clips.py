"""
Cut the test part out of each camera video, using test_starts.json written by prepare_dataset.py.

Usage:
    python cut_test_clips.py "D:\\14__55" datasets\\primagaz\\test_starts.json --out test_clips

By default all cameras are cut from the SAME frame (the latest test start of all cameras), so the
test clips show the same moment from every angle. That is what the multi-camera ID test needs.
Use --per-video to cut each video at its own test start instead.
"""
import argparse
import json
import os

import cv2

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_dir", help="folder with the original camera videos")
    ap.add_argument("test_starts", help="test_starts.json from prepare_dataset.py")
    ap.add_argument("--out", default="test_clips", help="output folder (default test_clips)")
    ap.add_argument("--per-video", action="store_true", help="cut each video at its own test start")
    args = ap.parse_args()

    starts = {k: v for k, v in json.load(open(args.test_starts)).items() if v is not None}
    if not starts:
        raise SystemExit("test_starts.json has no test starts. Run prepare_dataset.py with --test > 0.")
    common = max(starts.values())
    os.makedirs(args.out, exist_ok=True)

    files = {os.path.splitext(f)[0]: os.path.join(args.video_dir, f)
             for f in os.listdir(args.video_dir) if f.lower().endswith(VIDEO_EXT)}
    for name, start in sorted(starts.items()):
        if name not in files:
            print(f"  ! no video named {name}.* in {args.video_dir}, skipped")
            continue
        start = start if args.per_video else common
        cap = cv2.VideoCapture(files[name])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(3)), int(cap.get(4))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        out_path = os.path.join(args.out, f"{name}_test.mp4")
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.write(frame)
            n += 1
        cap.release(); out.release()
        print(f"  {name}: from frame {start} ({start / fps:.0f} s), {n} frames ({n / fps:.0f} s) -> {out_path}")


if __name__ == "__main__":
    main()