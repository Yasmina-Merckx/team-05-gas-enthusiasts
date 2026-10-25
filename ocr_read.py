"""
Read the TARE weight and the (re)certification YEAR of every bottle with OCR (EasyOCR), using the crops that
multicam_ids.py saved per global ID, and (optionally) compare with the ground-truth year/tarra from match_logfile.py.

Per crop:   upscale + CLAHE contrast -> EasyOCR (also on 90/180/270 rotations with --rotate) -> text pieces.
Parsing:    year = 4 digits 2000..2045 ("2O3O" -> "2030": O/o/D -> 0, I/l -> 1, S -> 5, B -> 8)
            tare = number with one decimal 5.0..30.0 ("10.7", "10,7", "10.7 KG")
Per bottle: every candidate gets a vote weighted by OCR confidence, over all crops and cameras.
            The winner needs >= --min-votes crops agreeing, otherwise the value is "?" (unreadable -> NOK).

Usage:
    python ocr_read.py multicam_14_55 --match match_14_55.csv --out ocr_14_55.csv
    python ocr_read.py multicam_14_55 --match match_14_55.csv --ids 2-20 --save-debug ocr_debug   # quick look
Tip: OCR wants pixels. Crops from the original 2704x1520 videos read much better than from re-encoded clips.
"""
import argparse
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})
YEAR_RE = re.compile(r"(?<!\d)(20[0-4]\d)(?!\d)")
TARE_RE = re.compile(r"(?<!\d)(\d{1,2})\s?[.,]\s?(\d)(?!\d)")


def parse(text):
    """Return (years, tares) found in one OCR text piece."""
    t = text.translate(FIX)
    years = [int(y) for y in YEAR_RE.findall(t) if 2000 <= int(y) <= 2045]
    tares = []
    for a, b in TARE_RE.findall(t):
        v = float(f"{a}.{b}")
        if 5.0 <= v <= 30.0:
            tares.append(v)
    return years, tares


def preprocess(img, min_h):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.shape[0] < min_h:
        s = min_h / g.shape[0]
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)


def pick(votes, min_votes):
    """votes: {value: [conf, ...]} -> (value or '?', n_votes, total_conf)"""
    if not votes:
        return "?", 0, 0.0
    v, c = max(votes.items(), key=lambda kv: sum(kv[1]))
    return (v if len(c) >= min_votes else "?"), len(c), round(sum(c), 2)


def parse_ids(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="multicam_ids.py output folder (crops_index.csv + crops/)")
    ap.add_argument("--match", help="match_*.csv from match_logfile.py, to compare with the Excel year/tarra")
    ap.add_argument("--out", default="ocr.csv")
    ap.add_argument("--per-id", type=int, default=12, help="max crops per bottle, spread over the cameras (default 12)")
    ap.add_argument("--min-votes", type=int, default=2, help="crops that must agree (default 2)")
    ap.add_argument("--min-height", type=int, default=800, help="upscale crops to at least this height (default 800)")
    ap.add_argument("--rotate", action="store_true", help="also try rotated text (slower)")
    ap.add_argument("--ids", help="only these global IDs, e.g. 2-20,35")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--model-dir", default="easyocr_models",
                    help="where EasyOCR stores its downloaded models (default ./easyocr_models, not in git)")
    ap.add_argument("--save-debug", metavar="DIR", help="save preprocessed crops with the read text drawn on them")
    a = ap.parse_args()

    import easyocr
    os.makedirs(a.model_dir, exist_ok=True)
    os.makedirs(os.path.join(a.model_dir, "user_network"), exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=not a.cpu, model_storage_directory=a.model_dir,
                            user_network_directory=os.path.join(a.model_dir, "user_network"))

    crops = pd.read_csv(os.path.join(a.run_dir, "crops_index.csv"))
    if a.ids:
        crops = crops[crops.global_id.isin(parse_ids(a.ids))]
    if a.save_debug:
        os.makedirs(a.save_debug, exist_ok=True)

    rows = []
    for gid, grp in crops.groupby("global_id"):
        # spread the crop budget over cameras and over time
        grp = grp.sort_values(["camera", "frame"])
        per_cam = max(1, a.per_id // grp.camera.nunique())
        sel = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(per_cam, len(g))).astype(int)]
                         for _, g in grp.groupby("camera")])
        yv, tv, texts = defaultdict(list), defaultdict(list), []
        for _, c in sel.iterrows():
            img = cv2.imread(os.path.join(a.run_dir, c.crop_path.replace("\\", os.sep)))
            if img is None:
                continue
            pre = preprocess(img, a.min_height)
            res = reader.readtext(pre, rotation_info=[90, 180, 270] if a.rotate else None)
            years_c, tares_c = set(), set()        # one vote per value per crop
            for _, text, conf in res:
                ys, ts = parse(text)
                for y in ys:
                    if y not in years_c:
                        years_c.add(y); yv[y].append(conf)
                for t in ts:
                    if t not in tares_c:
                        tares_c.add(t); tv[t].append(conf)
                texts.append(text)
            if a.save_debug:
                dbg = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)
                for box, text, conf in res:
                    p = np.array(box, dtype=np.int32)
                    cv2.polylines(dbg, [p], True, (0, 255, 0), 2)
                    cv2.putText(dbg, f"{text} {conf:.2f}", tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.imwrite(os.path.join(a.save_debug, f"ID{int(gid):03d}_{c.camera}_f{int(c.frame):06d}.jpg"), dbg)
        year, ny, cy = pick(yv, a.min_votes)
        tare, nt, ct = pick(tv, a.min_votes)
        rows.append({"global_id": gid, "ocr_year": year, "year_votes": ny, "ocr_tare": tare, "tare_votes": nt,
                     "crops_read": len(sel), "raw_text": " | ".join(texts)[:300]})
        print(f"ID {int(gid):3d}: year {year!s:>4} ({ny} votes)  tare {tare!s:>4} ({nt} votes)")

    res = pd.DataFrame(rows)

    if a.match:
        m = pd.read_csv(a.match)[["global_id", "status", "year", "tarra"]]
        res = res.merge(m, on="global_id", how="left")
        gy = pd.to_numeric(res.year, errors="coerce")
        gt = pd.to_numeric(res.tarra, errors="coerce")
        oy = pd.to_numeric(res.ocr_year, errors="coerce")
        ot = pd.to_numeric(res.ocr_tare, errors="coerce")
        keep = res.status.notna() & (gy != 1900)                     # matched, not a placeholder row
        res["year_ok"] = np.where(gy.notna() & oy.notna(), oy == gy, np.nan)
        res["tare_ok"] = np.where(gt.notna() & ot.notna(), (ot - gt).abs() <= 0.1, np.nan)

        def line(name, ours, truth):
            k = keep & truth.notna()
            read = k & ours.notna()
            right = read & (((ours - truth).abs() <= 0.1) if name == "tare" else (ours == truth))
            wrong = read & ~right
            false_read = keep & truth.isna() & ours.notna()
            print(f"{name:4s}: Excel readable {int(k.sum())} | we read {int(read.sum())} ({read.sum() / max(1, k.sum()):.0%})"
                  f" | correct {int(right.sum())} ({right.sum() / max(1, read.sum()):.0%} of read)"
                  f" | wrong {int(wrong.sum())} | read although Excel says '?': {int(false_read.sum())}")

        print("\n== OCR vs ground truth (matched bottles, placeholder rows skipped)")
        line("year", oy, gy)
        line("tare", ot, gt)

    res.to_csv(a.out, index=False)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()