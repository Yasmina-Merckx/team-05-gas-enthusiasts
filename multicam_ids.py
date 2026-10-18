"""
Give every gas bottle ONE global ID across several cameras that film the same inspection spot.

Idea
----
All cameras look at the same spot on the conveyor. At any moment, the bottle standing at that spot is
the same physical bottle in every camera. So we do not need to recognise bottles by their looks
(they all look alike); we match them by TIME:

  1. Per camera: detect + track bottles (YOLO + ByteTrack).
  2. Per camera: per frame, pick the "spot bottle" = the largest box (big enough to be at the spot).
  3. Per camera: cut the timeline into VISITS (one visit = one bottle standing at the spot).
     Short flickers are dropped; a tracker ID switch on the same bottle is merged back.
  4. Estimate the time offset between cameras (in case the videos do not start at the same moment)
     by sliding the visit timelines until they overlap best.
  5. Visits from different cameras that overlap in time are the same bottle -> one global ID.
     Global IDs are given in order of arrival, so they increase 1, 2, 3, ...
  6. Write a CSV (one row per bottle) and a grid video with the global ID on every view.

Usage
-----
    python multicam_ids.py runs\\detect\\primagaz_det_v2\\weights\\best.pt ^
        test_clips\\14_55_front_cropped_test.mp4 ^
        test_clips\\14_55_back_left_cropped_test.mp4 ^
        test_clips\\14_55_back_right_cropped_test.mp4 ^
        --out multicam_out

Outputs in --out:
    bottles.csv      one row per global ID: when and in which cameras it was seen
    visits.csv       one row per camera visit (for debugging)
    multicam.mp4     grid video with the global IDs (skip with --no-video)
    crops/ID_007/... with --save-crops N: N crops per bottle per camera, the input for classification
    crops_index.csv  list of all crops (global_id, camera, frame, path)
"""
import argparse
import csv
import os
from dataclasses import dataclass, field

import cv2
import numpy as np


# --------------------------------------------------------------------------- data

@dataclass
class Visit:
    cam: int
    start: int                     # first frame index (in this camera's video)
    end: int                       # last frame index
    ids: set = field(default_factory=set)        # tracker IDs seen during the visit
    frames: dict = field(default_factory=dict)   # frame index -> box (x1, y1, x2, y2)
    gid: int = 0                   # global ID, filled in later

    @property
    def n(self):
        return len(self.frames)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- step 1: detect + track

def track_camera(weights, video, conf, tracker, vid_stride):
    """Return (dets, info). dets[frame_index] = list of (track_id, (x1,y1,x2,y2), conf); id -1 = untracked."""
    from ultralytics import YOLO
    model = YOLO(weights)          # fresh model per camera, so tracker state never leaks between cameras
    cap = cv2.VideoCapture(video)
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 25, "w": int(cap.get(3)), "h": int(cap.get(4)),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    dets = {}
    for i, r in enumerate(model.track(video, stream=True, persist=True, tracker=tracker, conf=conf,
                                      vid_stride=vid_stride, verbose=False)):
        t = i * vid_stride
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            dets[t] = []
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        cf = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else np.full(len(xyxy), -1)
        dets[t] = [(int(k), tuple(map(float, b)), float(c)) for k, b, c in zip(ids, xyxy, cf)]
    return dets, info


# --------------------------------------------------------------------------- steps 2-3: visits per camera

def spot_bottle(frame_dets, frame_area, min_area):
    """Largest box that is big enough to be the bottle at the inspection spot, or None."""
    best = None
    for tid, box, c in frame_dets:
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area >= min_area * frame_area and (best is None or area > best[2]):
            best = (tid, box, area)
    return best


def build_visits(cam, dets, frame_area, min_area, iou_thr, max_gap, min_len):
    """Cut one camera's timeline into visits of one bottle at the spot."""
    visits, cur, last_t, last_box = [], None, None, None
    for t in sorted(dets):
        s = spot_bottle(dets[t], frame_area, min_area)
        if s is None:
            continue
        tid, box, _ = s
        same = (cur is not None and t - last_t <= max_gap and
                ((tid != -1 and tid in cur.ids) or iou(box, last_box) >= iou_thr))
        if not same:
            if cur is not None:
                visits.append(cur)
            cur = Visit(cam=cam, start=t, end=t)
        cur.end = t
        cur.frames[t] = box
        if tid != -1:
            cur.ids.add(tid)
        last_t, last_box = t, box
    if cur is not None:
        visits.append(cur)

    # drop flickers, then merge neighbouring visits that share a tracker ID (= same bottle, brief dropout)
    visits = [v for v in visits if v.n >= min_len]
    merged = []
    for v in visits:
        if merged and v.ids & merged[-1].ids and v.start - merged[-1].end <= 2 * max_gap:
            m = merged[-1]
            m.end, m.ids = v.end, m.ids | v.ids
            m.frames.update(v.frames)
        else:
            merged.append(v)
    return merged


# --------------------------------------------------------------------------- step 4: time offset between cameras

def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def estimate_offset(ref, other, max_offset, step):
    """Shift (in frames) to ADD to `other` so its visits line up best with `ref`."""
    best_d, best_score = 0, -1
    for d in range(-max_offset, max_offset + 1, step):
        score = sum(overlap(r.start, r.end, o.start + d, o.end + d) for r in ref for o in other)
        if score > best_score or (score == best_score and abs(d) < abs(best_d)):
            best_d, best_score = d, score
    return best_d


# --------------------------------------------------------------------------- step 5: global IDs

def assign_global_ids(visits_per_cam, offsets, min_overlap):
    """Group visits of different cameras that overlap in time; number groups by arrival time."""
    allv = sorted((v for vs in visits_per_cam for v in vs), key=lambda v: v.start + offsets[v.cam])
    groups = []   # each: {"start", "end", "visits": {cam: Visit}}
    for v in allv:
        s, e = v.start + offsets[v.cam], v.end + offsets[v.cam]
        best, best_frac = None, 0.0
        for g in groups:
            if v.cam in g["visits"]:
                continue
            frac = overlap(s, e, g["start"], g["end"]) / max(1, min(e - s + 1, g["end"] - g["start"] + 1))
            if frac > best_frac:
                best, best_frac = g, frac
        if best is not None and best_frac >= min_overlap:
            best["visits"][v.cam] = v
            best["start"], best["end"] = min(best["start"], s), max(best["end"], e)
        else:
            groups.append({"start": s, "end": e, "visits": {v.cam: v}})
    groups.sort(key=lambda g: g["start"])
    for gid, g in enumerate(groups, start=1):
        g["gid"] = gid
        for v in g["visits"].values():
            v.gid = gid
    return groups


# --------------------------------------------------------------------------- step 6: outputs

def write_csvs(out_dir, groups, visits_per_cam, names, fps, offsets):
    with open(os.path.join(out_dir, "bottles.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["global_id", "start_s", "end_s", "n_cameras"] + [f"seen_in_{n}" for n in names])
        for g in groups:
            w.writerow([g["gid"], f"{g['start'] / fps:.2f}", f"{g['end'] / fps:.2f}", len(g["visits"])] +
                       [int(c in g["visits"]) for c in range(len(names))])
    with open(os.path.join(out_dir, "visits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "global_id", "start_frame", "end_frame", "start_s_aligned", "frames_seen",
                    "tracker_ids"])
        for c, vs in enumerate(visits_per_cam):
            for v in vs:
                w.writerow([names[c], v.gid, v.start, v.end, f"{(v.start + offsets[c]) / fps:.2f}", v.n,
                            " ".join(map(str, sorted(v.ids)))])


def draw_tile(frame, dets_t, spot_lookup, tile_w, tile_h, name):
    """Resize first, then draw at tile scale, so boxes and the ID tag look the same in every view."""
    H, W = frame.shape[:2]
    sx, sy = tile_w / W, tile_h / H
    tile = cv2.resize(frame, (tile_w, tile_h))
    bar_h = max(24, tile_h // 18)                    # camera-name bar at the top of the tile

    def scaled(box):
        x1, y1, x2, y2 = box
        return int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)

    for tid, box, c in dets_t:                       # every detection: thin grey box
        x1, y1, x2, y2 = scaled(box)
        cv2.rectangle(tile, (x1, y1), (x2, y2), (170, 170, 170), 1)

    if spot_lookup is not None:                      # the spot bottle: green box + global ID tag
        gid, box = spot_lookup
        x1, y1, x2, y2 = scaled(box)
        cv2.rectangle(tile, (x1, y1), (x2, y2), (60, 220, 60), max(2, tile_w // 320))

        label = f"ID {gid}"
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, tile_w / 520
        thick = max(2, tile_w // 320)
        (tw, th), base = cv2.getTextSize(label, font, scale, thick)
        pad = max(4, th // 3)
        tag_w, tag_h = tw + 2 * pad, th + base + 2 * pad
        # x: start at the box's left edge, but never past the tile's right edge
        tx = min(max(0, x1), tile_w - tag_w)
        # y: above the box if there is room below the name bar, otherwise just inside the box
        ty = y1 - tag_h if y1 - tag_h >= bar_h else max(bar_h, y1)
        ty = min(ty, tile_h - tag_h)
        cv2.rectangle(tile, (tx, ty), (tx + tag_w, ty + tag_h), (60, 220, 60), -1)
        cv2.putText(tile, label, (tx + pad, ty + pad + th), font, scale, (0, 0, 0), thick, cv2.LINE_AA)

    cv2.rectangle(tile, (0, 0), (tile_w, bar_h), (0, 0, 0), -1)
    cv2.putText(tile, name, (8, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, bar_h / 45, (255, 255, 255), 1,
                cv2.LINE_AA)
    return tile


def write_video(out_path, videos, names, all_dets, visits_per_cam, offsets, fps, tile_w, vid_stride, groups):
    caps = [cv2.VideoCapture(v) for v in videos]
    w0, h0 = int(caps[0].get(3)), int(caps[0].get(4))
    tile_h = int(tile_w * h0 / w0) // 2 * 2
    cols = 2 if len(videos) > 1 else 1
    rows = (len(videos) + 1 + cols - 1) // cols          # +1 tile for the info panel
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / vid_stride, (cols * tile_w, rows * tile_h))

    lookup = [{t: (v.gid, b) for v in vs for t, b in v.frames.items()} for vs in visits_per_cam]
    # aligned time axis: aligned = frame + offset, so this camera's frame = aligned - offset
    lo = min(offsets)
    hi = max(max(all_dets[c]) + offsets[c] for c in range(len(videos)) if all_dets[c])
    pos = [0] * len(videos)                      # next frame index each capture will return
    for aligned in range(lo, hi + 1, vid_stride):
        tiles = []
        for c, cap in enumerate(caps):
            t = aligned - offsets[c]
            frame = None
            if t in all_dets[c]:
                if pos[c] != t:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
                ok, frame = cap.read()
                pos[c] = t + 1
                if not ok:
                    frame = None
            if frame is None:
                tiles.append(np.zeros((tile_h, tile_w, 3), np.uint8))
                continue
            tiles.append(draw_tile(frame, all_dets[c].get(t, []), lookup[c].get(t), tile_w, tile_h, names[c]))
        seen = [g["gid"] for g in groups if g["start"] <= aligned]
        panel = np.zeros((tile_h, tile_w, 3), np.uint8)
        lines = [f"time {aligned / fps:6.1f} s", f"bottles counted: {len(seen)}",
                 f"last ID: {seen[-1] if seen else '-'}", "green: spot bottle + ID", "grey: other bottles"]
        fs = tile_w / 900
        for k, line in enumerate(lines):
            cv2.putText(panel, line, (16, int(40 * fs / 0.7) + int(34 * fs / 0.7) * k),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
        tiles.append(panel)
        while len(tiles) < rows * cols:
            tiles.append(np.zeros((tile_h, tile_w, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        out.write(grid)
    for cap in caps:
        cap.release()
    out.release()


# --------------------------------------------------------------------------- step 7: crops for classification

def save_crops(out_dir, videos, names, visits_per_cam, per_visit, pad):
    """Save evenly spread crops of every bottle visit: crops/ID_007/<camera>_f001234.jpg.

    These crops are the input for the OK/NOK classification step: every global ID gets images from
    every camera that saw it, and can later be linked to its logfile row (OK/NOK label).
    """
    rows = []
    for c, (video, name) in enumerate(zip(videos, names)):
        wanted = {}                                   # frame index -> list of (gid, box)
        for v in visits_per_cam[c]:
            ts = sorted(v.frames)
            if len(ts) <= per_visit:
                pick = ts
            elif per_visit == 1:
                pick = [ts[len(ts) // 2]]
            else:
                pick = sorted({ts[round(k * (len(ts) - 1) / (per_visit - 1))] for k in range(per_visit)})
            for t in pick:
                wanted.setdefault(t, []).append((v.gid, v.frames[t]))
        cap = cv2.VideoCapture(video)
        pos = 0
        for t in sorted(wanted):
            if pos != t:
                cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, frame = cap.read()
            pos = t + 1
            if not ok:
                continue
            H, W = frame.shape[:2]
            for gid, (x1, y1, x2, y2) in wanted[t]:
                pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
                xa, ya = max(0, int(x1 - pw)), max(0, int(y1 - ph))
                xb, yb = min(W, int(x2 + pw)), min(H, int(y2 + ph))
                if xb - xa < 8 or yb - ya < 8:
                    continue
                d = os.path.join(out_dir, "crops", f"ID_{gid:03d}")
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, f"{name}_f{t:06d}.jpg")
                cv2.imwrite(path, frame[ya:yb, xa:xb])
                rows.append([gid, name, t, os.path.relpath(path, out_dir)])
        cap.release()
    with open(os.path.join(out_dir, "crops_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["global_id", "camera", "frame", "crop_path"])
        w.writerows(sorted(rows))
    return len(rows)


# --------------------------------------------------------------------------- main

def run(weights, videos, out_dir, conf=0.4, tracker="bytetrack.yaml", vid_stride=1, min_area=0.05,
        iou_thr=0.3, max_gap_s=0.5, min_len_s=0.5, max_offset_s=5.0, min_overlap=0.3, tile_w=640,
        make_video=True, track_fn=None, crops_per_visit=0, crop_pad=0.05):
    os.makedirs(out_dir, exist_ok=True)
    track_fn = track_fn or (lambda v: track_camera(weights, v, conf, tracker, vid_stride))
    names = [os.path.splitext(os.path.basename(v))[0] for v in videos]

    all_dets, infos = [], []
    for v, n in zip(videos, names):
        print(f"Tracking {n} ...")
        d, info = track_fn(v)
        all_dets.append(d)
        infos.append(info)
    fps = infos[0]["fps"]
    gap, min_len = max(1, int(max_gap_s * fps)), max(1, int(min_len_s * fps / vid_stride))

    visits_per_cam = [build_visits(c, all_dets[c], infos[c]["w"] * infos[c]["h"], min_area, iou_thr, gap, min_len)
                      for c in range(len(videos))]
    for n, vs in zip(names, visits_per_cam):
        print(f"  {n}: {len(vs)} bottle visits at the spot")

    offsets = [0] + [estimate_offset(visits_per_cam[0], visits_per_cam[c], int(max_offset_s * fps),
                                     max(1, vid_stride)) for c in range(1, len(videos))]
    for n, o in zip(names, offsets):
        print(f"  offset {n}: {o:+d} frames ({o / fps:+.2f} s)")

    groups = assign_global_ids(visits_per_cam, offsets, min_overlap)
    full = sum(len(g["visits"]) == len(videos) for g in groups)
    print(f"\nGlobal IDs: {len(groups)} bottles, {full} seen in all {len(videos)} cameras, "
          f"{len(groups) - full} in fewer cameras (check these in the video)")

    write_csvs(out_dir, groups, visits_per_cam, names, fps, offsets)
    if crops_per_visit > 0:
        n = save_crops(out_dir, videos, names, visits_per_cam, crops_per_visit, crop_pad)
        print(f"Saved {n} bottle crops in {os.path.join(out_dir, 'crops')} (index: crops_index.csv)")
    if make_video:
        print("Writing grid video ...")
        write_video(os.path.join(out_dir, "multicam.mp4"), videos, names, all_dets, visits_per_cam, offsets,
                    fps, tile_w, vid_stride, groups)
    print(f"Done. Results in {out_dir}")
    return groups, visits_per_cam, offsets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="trained detector, e.g. runs/detect/primagaz_det_v2/weights/best.pt")
    ap.add_argument("videos", nargs="+", help="one video per camera; the FIRST is the reference for the offset")
    ap.add_argument("--out", default="multicam_out")
    ap.add_argument("--conf", type=float, default=0.4, help="detection confidence threshold")
    ap.add_argument("--vid-stride", type=int, default=1, help="process every n-th frame (faster)")
    ap.add_argument("--min-area", type=float, default=0.05,
                    help="spot bottle must cover at least this fraction of the frame (default 0.05)")
    ap.add_argument("--max-gap", type=float, default=0.5, help="seconds a bottle may be missed inside one visit")
    ap.add_argument("--min-len", type=float, default=0.5, help="visits shorter than this (s) are ignored")
    ap.add_argument("--max-offset", type=float, default=5.0, help="largest time offset between cameras to search (s)")
    ap.add_argument("--min-overlap", type=float, default=0.3, help="time overlap needed to call visits the same bottle")
    ap.add_argument("--tile-width", type=int, default=640)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--save-crops", type=int, default=0, metavar="N",
                    help="save N evenly spread crops per bottle per camera for classification (e.g. 10)")
    ap.add_argument("--crop-pad", type=float, default=0.05, help="extra margin around each crop (fraction of box)")
    a = ap.parse_args()
    run(a.weights, a.videos, a.out, conf=a.conf, vid_stride=a.vid_stride, min_area=a.min_area,
        max_gap_s=a.max_gap, min_len_s=a.min_len, max_offset_s=a.max_offset, min_overlap=a.min_overlap,
        tile_w=a.tile_width, make_video=not a.no_video, crops_per_visit=a.save_crops, crop_pad=a.crop_pad)


if __name__ == "__main__":
    main()