"""
Demo video of the full application: the 3 side cameras (+ top) side by side, synchronised, with for the bottle
at the inspection spot its box, global ID and decision (green FILL / red PUSH), and a panel with what the system
read: tare, year, classifier score, reason. Optional: the operator's decision next to it (--match), for the
evaluation part of a presentation.

Everything comes from files the pipeline already wrote, so the video is reproducible:
  multicam_<s>_c25\\bottles.csv, visits.csv   (when each bottle stands at the spot, camera offsets)
  multicam_<s>_c25\\crops_index.csv            (top-camera offset, if the top camera was added)
  decisions_<s>.csv                            (decide.py)
Boxes are drawn by running the bottle detector on the shown frames (--detector), the largest box = the spot.

Usage:
    python render_demo.py --run-dir multicam_13_32_c25 --decisions decisions_13_32.csv ^
        --videos D:\\13_32\\13_32_front_cropped.mp4 D:\\13_32\\13_32_back_left_cropped.mp4 D:\\13_32\\13_32_back_right_cropped.mp4 ^
        --top D:\\13_32\\13_32_top_cropped.mp4 --detector runs\\detect\\primagaz_det_v2\\weights\\best.pt ^
        --start 60 --duration 90 --out demo_13_32.mp4 [--match match_13_32.csv]
The videos must be the same ones, in the same order, as given to multicam_ids.py (front first).
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

GREEN, RED, GREY, WHITE, YELLOW = (60, 200, 60), (50, 50, 230), (160, 160, 160), (255, 255, 255), (0, 220, 255)


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def camera_shifts(run_dir, names, fps):
    """video_time = aligned_time + shift, per side camera, from visits.csv."""
    v = pd.read_csv(os.path.join(run_dir, "visits.csv"))
    shifts = {}
    for n in names:
        g = v[v.camera == n]
        shifts[n] = float(np.median(g.start_frame / fps[n] - g.start_s_aligned)) if len(g) else 0.0
    return shifts


def top_shift(run_dir, top_name, fps_top):
    """Top crops were taken around the middle of each stop: shift = median(top time - middle of the stop)."""
    c = pd.read_csv(os.path.join(run_dir, "crops_index.csv"))
    b = pd.read_csv(os.path.join(run_dir, "bottles.csv")).set_index("global_id")
    t = c[c.camera == top_name]
    if t.empty:
        return None
    mid = (b.start_s + b.end_s) / 2
    per = t.groupby("global_id").frame.mean() / fps_top - mid.reindex(t.global_id.unique()).values
    return float(np.median(per))


class Reader:
    """Sequential reader that jumps forward by grabbing (fast) and seeks only when needed."""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos, self.last = 0, None

    def at(self, idx):
        if idx < 0 or idx >= self.n:
            return None
        if idx < self.pos - 1 or idx > self.pos + 300:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self.pos = idx
        if idx == self.pos - 1 and self.last is not None:
            return self.last
        while self.pos < idx:
            self.cap.grab()
            self.pos += 1
        ok, fr = self.cap.read()
        self.pos += 1
        self.last = fr if ok else None
        return self.last


def spot_box(model, frame, conf, min_area):
    if model is None or frame is None:
        return None, []
    r = model(frame, conf=conf, verbose=False)[0]
    if r.boxes is None or not len(r.boxes):
        return None, []
    bx = r.boxes.xyxy.cpu().numpy()
    area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
    k = int(np.argmax(area))
    big = bx[k] if area[k] >= min_area * frame.shape[0] * frame.shape[1] else None
    return big, [b for i, b in enumerate(bx) if i != k or big is None]


def label(img, text, x, y, color, scale=0.6, thick=2):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = int(min(max(0, x), img.shape[1] - w - 4))
    y = int(max(h + 6, y))
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y + 2), color, -1)
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--decisions", required=True, help="decisions_<s>.csv from decide.py")
    ap.add_argument("--videos", nargs="+", required=True, help="side-camera videos, same order as multicam_ids.py")
    ap.add_argument("--top", help="top-camera video (if add_top_camera.py was run)")
    ap.add_argument("--detector", help="bottle detector weights (boxes); without it only labels are drawn")
    ap.add_argument("--match", help="match_<s>.csv: also show the operator's decision and the true tare/year")
    ap.add_argument("--start", type=float, default=0.0, help="start, seconds in front-camera time")
    ap.add_argument("--duration", type=float, default=60.0, help="seconds of video to render")
    ap.add_argument("--stride", type=int, default=2, help="use every n-th frame (default 2: half the frame rate)")
    ap.add_argument("--tile-width", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-area", type=float, default=0.05)
    ap.add_argument("--out", default="demo.mp4")
    a = ap.parse_args()

    bottles = pd.read_csv(os.path.join(a.run_dir, "bottles.csv"))
    dec = pd.read_csv(a.decisions).set_index("global_id")
    truth = pd.read_csv(a.match).set_index("global_id") if a.match else None

    names = [os.path.splitext(os.path.basename(p))[0] for p in a.videos]
    readers = {n: Reader(p) for n, p in zip(names, a.videos)}
    shifts = camera_shifts(a.run_dir, names, {n: r.fps for n, r in readers.items()})
    if a.top:
        tn = os.path.splitext(os.path.basename(a.top))[0]
        readers[tn] = Reader(a.top)
        ts = top_shift(a.run_dir, tn, readers[tn].fps)
        if ts is None:
            print("No top crops in crops_index.csv (add_top_camera.py not run?): top camera left out")
            del readers[tn]
        else:
            shifts[tn] = ts
            names.append(tn)
    print("Camera time shifts (s):", {n: round(s, 2) for n, s in shifts.items()})

    model = None
    if a.detector:
        from ultralytics import YOLO
        model = YOLO(a.detector)

    ref = readers[names[0]]
    tw = a.tile_width
    fr0 = ref.at(int(a.start * ref.fps)) if ref.n else None
    th = int(tw * (fr0.shape[0] / fr0.shape[1])) if fr0 is not None else int(tw * 9 / 16)
    cols = 2
    rows_ = int(np.ceil(len(names) / cols))
    panel_h = 195
    W, H = cols * tw, rows_ * th + panel_h
    fps_out = ref.fps / a.stride
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))

    def color_of(gid):
        if gid is None or gid not in dec.index:
            return GREY
        return GREEN if dec.at[gid, "decision"] == "FILL" else RED

    n_out = int(a.duration * fps_out)
    for i in range(n_out):
        t = a.start + i / fps_out
        cur = bottles[(bottles.start_s <= t) & (bottles.end_s >= t)]
        gid = int(cur.global_id.iloc[0]) if len(cur) else None
        canvas = np.zeros((H, W, 3), np.uint8)
        for k, n in enumerate(names):
            r = readers[n]
            fr = r.at(int(round((t + shifts[n]) * r.fps)))
            tile = np.zeros((th, tw, 3), np.uint8)
            if fr is not None:
                big, others = spot_box(model, fr, a.conf, a.min_area)
                sx, sy = tw / fr.shape[1], th / fr.shape[0]
                tile = cv2.resize(fr, (tw, th))
                for b in others:
                    cv2.rectangle(tile, (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy)), GREY, 1)
                if big is not None:
                    c = color_of(gid)
                    p0, p1 = (int(big[0] * sx), int(big[1] * sy)), (int(big[2] * sx), int(big[3] * sy))
                    cv2.rectangle(tile, p0, p1, c, 3)
                    if gid is not None:
                        txt = f"ID {gid}" + (f" {dec.at[gid, 'decision']}" if gid in dec.index else "")
                        label(tile, txt, p0[0], p0[1] - 4, c)
            label(tile, n, 4, 22, WHITE, 0.55, 1)
            y0, x0 = (k // cols) * th, (k % cols) * tw
            canvas[y0:y0 + th, x0:x0 + tw] = tile

        # info panel
        py = rows_ * th
        cv2.putText(canvas, f"t = {t:6.1f} s", (W - 170, py + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
        if gid is not None and gid in dec.index:
            row = dec.loc[gid]
            c = color_of(gid)
            tare, year = num(row.ocr_tare), num(row.ocr_year)
            head = f"ID {gid}: {row.decision}" + (f" with tare {tare:.2f} kg" if row.decision == "FILL" and tare else "")
            cv2.putText(canvas, head, (16, py + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
            info = f"OCR tare {f'{tare:.2f} kg' if tare else '?'}  |  OCR year {int(year) if year else '?'}"
            cv2.putText(canvas, info, (16, py + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1)
            if isinstance(row.reason, str) and row.reason:
                cv2.putText(canvas, f"reason: {row.reason}", (16, py + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 1)
            if truth is not None and gid in truth.index:
                tr = truth.loc[gid]
                cv2.putText(canvas, f"operator: {tr.get('status', '?')}  |  true tare {tr.get('tarra', '?')}  |  "
                                    f"true year {tr.get('year', '?')}", (16, py + 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, YELLOW, 1)
        else:
            cv2.putText(canvas, "no bottle at the inspection spot", (16, py + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        GREY, 2)
        seen = dec[dec.index.isin(bottles[bottles.end_s <= t].global_id)]
        cv2.putText(canvas, f"so far: {len(seen)} bottles, FILL {int((seen.decision == 'FILL').sum())}, "
                            f"PUSH {int((seen.decision == 'PUSH').sum())}", (16, py + 178),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1)
        vw.write(canvas)
        if i % int(fps_out * 10) == 0:
            print(f"  {i / fps_out:5.0f} / {a.duration:.0f} s", flush=True)
    vw.release()
    print(f"Saved {a.out} ({W}x{H}, {fps_out:.1f} fps)")


if __name__ == "__main__":
    main()