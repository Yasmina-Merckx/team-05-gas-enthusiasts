"""
Check the camera offsets that multicam_ids.py found, with a second, independent method.

multicam_ids.py aligns the cameras by sliding their bottle-stop timelines over each other.
This script measures the offsets again from the motion in the videos (the same method that
add_top_camera.py uses for the top camera) and prints both. If they differ by about one
bottle period, the tracker offset locked onto the neighbouring bottle.

Usage:
    python check_sync.py multicam_13_32_test_c25 D:\\13_32\\13_32_test_front_cropped.mp4 ^
        D:\\13_32\\13_32_test_back_left_cropped.mp4 D:\\13_32\\13_32_test_back_right_cropped.mp4
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from add_top_camera import motion_signal


def lag_curve(ref, other, dt, max_offset):
    """Correlation for every lag L (seconds), with other_time = ref_time + L."""
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    ref, other = z(ref), z(other)
    out = []
    for k in range(-int(max_offset / dt), int(max_offset / dt) + 1):
        a, b = (ref, other[k:]) if k >= 0 else (ref[-k:], other)
        n = min(len(a), len(b))
        if n >= 50:
            out.append((k * dt, float(np.mean(a[:n] * b[:n]))))
    return out


def peaks(curve, n=3, min_sep=1.0):
    best = []
    for lag, c in sorted(curve, key=lambda x: -x[1]):
        if all(abs(lag - l) >= min_sep for l, _ in best):
            best.append((lag, c))
        if len(best) == n:
            break
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("videos", nargs="+", help="side videos, same order as multicam_ids.py (first = reference)")
    ap.add_argument("--max-offset", type=float, default=15.0)
    a = ap.parse_args()

    v = pd.read_csv(os.path.join(a.run_dir, "visits.csv"))
    b = pd.read_csv(os.path.join(a.run_dir, "bottles.csv"))
    period = float(np.median(np.diff(np.sort(b.start_s.values))))
    print(f"Median time between bottles: {period:.1f} s\n")

    sigs = {}
    for p in a.videos:
        name = os.path.splitext(os.path.basename(p))[0]
        print(f"Measuring motion in {name} ...", flush=True)
        sigs[name] = motion_signal(p)
    ref_name = os.path.splitext(os.path.basename(a.videos[0]))[0]
    ref, dt, _ = sigs[ref_name]
    fps_ref = cv2.VideoCapture(a.videos[0]).get(cv2.CAP_PROP_FPS) or 30.0

    def tracker_shift(name, fps):
        g = v[v.camera == name]
        return float(np.median(g.start_frame / fps - g.start_s_aligned)) if len(g) else float("nan")

    shift_ref = tracker_shift(ref_name, fps_ref)
    print()
    for p in a.videos[1:]:
        name = os.path.splitext(os.path.basename(p))[0]
        sig, _, fps = sigs[name]
        trk = tracker_shift(name, fps) - shift_ref          # other_time - ref_time, from the tracker
        top3 = peaks(lag_curve(ref, sig, dt, a.max_offset))
        mot, corr = top3[0]
        diff = trk - mot
        flag = "OK" if abs(diff) < 0.5 else ("ONE BOTTLE OFF?" if abs(abs(diff) - period) < 0.4 * period else "DIFFERENT")
        print(f"{name}:")
        print(f"   tracker offset {trk:+6.2f} s | motion offset {mot:+6.2f} s (corr {corr:.2f}) | diff {diff:+.2f} s -> {flag}")
        print("   best motion peaks: " + ", ".join(f"{l:+.1f} s ({c:.2f})" for l, c in top3))


if __name__ == "__main__":
    main()