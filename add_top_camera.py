"""
Add the TOP camera to an existing multicam_ids.py result, without touching the global IDs.

The three side cameras already gave every bottle one global ID and a time window (bottles.csv, in the time of the
FIRST video passed to multicam_ids.py = the reference camera). This script:
  1. finds the time offset of the top video by comparing MOTION over time (mean frame difference) of the top
     video with that of the reference video: a bottle arriving/leaving makes both move at the same moment;
  2. for every global ID takes N top frames from the middle of its stop (in top-video time);
  3. saves them as crops of that same ID (crops/ID_###/<top camera>_f######.jpg) and adds them to crops_index.csv
     with camera = the top video's name. A backup of the original index is kept (crops_index_sidecams.csv).
The crop is: --roi x0,y0,x1,y1 (pixels of the top video) if given; else the largest bottle box from --detector if
given and found; else the whole frame.

Usage:
    python add_top_camera.py multicam_13_44_c25 D:\\13_44\\13_44_front_cropped.mp4 D:\\13_44\\13_44_top_cropped.mp4 --n 25 \\
        --detector runs\\detect\\primagaz_det_v2\\weights\\best.pt --save-check top_check.jpg
Check the printed offset and correlation, and look at the saved check image before using the crops.
"""
import argparse
import os
import shutil

import cv2
import numpy as np
import pandas as pd


def motion_signal(path, dt=0.2, width=160):
    """Mean absolute frame difference, sampled every dt seconds (small grey frames, fast)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * dt)))
    sig, prev, i = [], None, 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (width, int(width * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
            g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
            sig.append(0.0 if prev is None else float(np.mean(np.abs(g - prev))))
            prev = g
        i += 1
    cap.release()
    return np.array(sig), step / fps, fps


def best_lag(ref, top, dt, max_offset):
    """Lag L (seconds) maximising the correlation; top_time = ref_time + L."""
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    ref, top = z(ref), z(top)
    best, best_c = 0.0, -1.0
    for k in range(-int(max_offset / dt), int(max_offset / dt) + 1):
        if k >= 0:
            a, b = ref[:len(top) - k] if len(top) - k < len(ref) else ref, top[k:]
        else:
            a, b = ref[-k:], top
        n = min(len(a), len(b))
        if n < 50:
            continue
        c = float(np.mean(a[:n] * b[:n]))
        if c > best_c:
            best, best_c = k * dt, c
    return best, best_c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="multicam_ids.py output folder (bottles.csv, crops_index.csv)")
    ap.add_argument("ref_video", help="the FIRST video given to multicam_ids.py (its time is the reference)")
    ap.add_argument("top_video")
    ap.add_argument("--n", type=int, default=25, help="top crops per bottle (default 25)")
    ap.add_argument("--middle", type=float, default=0.6, help="part of each stop to sample (default middle 60%%)")
    ap.add_argument("--max-offset", type=float, default=10.0, help="largest offset searched, seconds (default 10)")
    ap.add_argument("--roi", help="fixed crop in the top video: x0,y0,x1,y1")
    ap.add_argument("--detector", help="bottle detector weights: crop the largest box (when no --roi)")
    ap.add_argument("--pad", type=float, default=0.10)
    ap.add_argument("--offset", type=float, help="skip the motion search and use this offset (seconds)")
    ap.add_argument("--save-check", help="save a sheet of top crops of a few bottles to check the result")
    a = ap.parse_args()

    bottles = pd.read_csv(os.path.join(a.run_dir, "bottles.csv"))
    cam = os.path.splitext(os.path.basename(a.top_video))[0]

    if a.offset is None:
        print("Measuring motion in both videos (a few minutes)...")
        ref_sig, dt, _ = motion_signal(a.ref_video)
        top_sig, dt_top, _ = motion_signal(a.top_video)
        if abs(dt - dt_top) > 1e-3:                       # different frame rates: resample top onto ref grid
            t_top = np.arange(len(top_sig)) * dt_top
            top_sig = np.interp(np.arange(0, t_top[-1], dt), t_top, top_sig)
        lag, corr = best_lag(ref_sig, top_sig, dt, a.max_offset)
        print(f"Top camera offset: {lag:+.2f} s (top time = reference time {lag:+.2f}); correlation {corr:.2f}")
        if corr < 0.3:
            print("WARNING: weak correlation. Check the crops (--save-check) or give --offset by hand.")
    else:
        lag = a.offset

    cap = cv2.VideoCapture(a.top_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {}                                              # frame -> global_id
    for _, b in bottles.iterrows():
        dur = b.end_s - b.start_s
        t0 = b.start_s + dur * (1 - a.middle) / 2
        t1 = b.end_s - dur * (1 - a.middle) / 2
        for t in np.linspace(t0, t1, a.n):
            f = int(round((t + lag) * fps))
            if 0 <= f < nframes:
                want.setdefault(f, int(b.global_id))

    det = None
    if a.detector and not a.roi:
        from ultralytics import YOLO
        det = YOLO(a.detector)
    roi = [int(v) for v in a.roi.split(",")] if a.roi else None

    rows, i, n_det = [], 0, 0
    frames = sorted(want)
    j = 0
    while j < len(frames):
        if not cap.grab():
            break
        if i == frames[j]:
            ok, fr = cap.retrieve()
            gid = want[i]
            if ok:
                H, W = fr.shape[:2]
                x0, y0, x1, y1 = 0, 0, W, H
                if roi:
                    x0, y0, x1, y1 = roi
                elif det is not None:
                    r = det(fr, conf=0.3, verbose=False)[0]
                    if r.boxes is not None and len(r.boxes):
                        bx = r.boxes.xyxy.cpu().numpy()
                        k = int(np.argmax((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])))
                        bx0, by0, bx1, by1 = bx[k]
                        pw, ph = (bx1 - bx0) * a.pad, (by1 - by0) * a.pad
                        x0, y0 = int(max(0, bx0 - pw)), int(max(0, by0 - ph))
                        x1, y1 = int(min(W, bx1 + pw)), int(min(H, by1 + ph))
                        n_det += 1
                crop = fr[y0:y1, x0:x1]
                d = os.path.join(a.run_dir, "crops", f"ID_{gid:03d}")
                os.makedirs(d, exist_ok=True)
                name = f"{cam}_f{i:06d}.jpg"
                cv2.imwrite(os.path.join(d, name), crop)
                rows.append({"global_id": gid, "camera": cam, "frame": i,
                             "crop_path": f"crops\\ID_{gid:03d}\\{name}"})
            j += 1
        i += 1
    cap.release()

    idx_path = os.path.join(a.run_dir, "crops_index.csv")
    backup = os.path.join(a.run_dir, "crops_index_sidecams.csv")
    if not os.path.exists(backup):
        shutil.copy2(idx_path, backup)
    idx = pd.read_csv(backup)                              # always rebuild from the side-camera index
    idx = pd.concat([idx, pd.DataFrame(rows)], ignore_index=True)
    idx.to_csv(idx_path, index=False)
    print(f"Saved {len(rows)} top crops for {len({r['global_id'] for r in rows})} bottles "
          f"(bottle box found in {n_det}); crops_index.csv now has camera '{cam}' too "
          f"(original kept as crops_index_sidecams.csv)")

    if a.save_check and rows:
        pick = pd.DataFrame(rows).groupby("global_id").head(1).head(12)
        tiles = []
        for _, r in pick.iterrows():
            im = cv2.imread(os.path.join(a.run_dir, r.crop_path.replace("\\", os.sep)))
            im = cv2.resize(im, (300, int(300 * im.shape[0] / im.shape[1])))
            im = cv2.copyMakeBorder(im, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.putText(im, f"ID {r.global_id}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(cv2.resize(im, (300, 330)))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(a.save_check, sheet)
        print(f"Check sheet: {a.save_check}")


if __name__ == "__main__":
    main()