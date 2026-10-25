"""
Link the global IDs from multicam_ids.py to the rows of the ground-truth Excel file, and (optionally)
build the OK/NOK classification dataset from the matched crops.

Why: multicam_ids.py numbers bottles 1, 2, 3, ... but the Excel numbers them its own way and may contain
bottles that are not in the video (or the other way round). Pairing them by position breaks after the first
missed or extra bottle. Instead we use the bottle COLOUR, as the lecturer suggested:

  1. For every global ID, measure its colour (black / cyan / purple) from its crops (HSV colour space).
  2. Align our colour sequence with the Excel's colour sequence (Needleman-Wunsch, like DNA alignment):
     equal colours score, different colours cost, and a skipped bottle on either side costs a little.
     The long runs of black bottles are anchored by the cyan ones in between.
  3. Every matched global ID gets the Excel row: OK/NOK status, colour, year, tare.

Usage:
    python match_logfile.py multicam_14_43 14_43_ground_truth_ai_app.xlsx --out match_14_43.csv
    python match_logfile.py multicam_14_43 14_43_ground_truth_ai_app.xlsx --out match_14_43.csv \\
        --make-dataset datasets/cls --split trainval
    python match_logfile.py multicam_14_55 14_55_ground_truth_ai_app.xlsx --out match_14_55.csv \\
        --make-dataset datasets/cls --split test

Output CSV (one row per global ID): global_id, gt_id, our_color, gt_color, color_agrees, status, year, tarra,
Pr_Tare_KG, n_cameras, cyan_fraction. Rows without gt_id were not matched to the Excel.
With --make-dataset the crops are copied to <dir>/{train,val,test}/{OK,NOK}/ (val = every 5th matched bottle
when --split trainval), so all crops of one bottle always land in the same split.
"""
import argparse
import os
import shutil

import cv2
import numpy as np
import pandas as pd

# OpenCV hue runs 0..180. Cyan/teal bottles sit around 80-105, purple around 125-160.
CYAN_HUE, PURPLE_HUE = (75, 110), (120, 165)


def colour_of_crop(path):
    """Fraction of clearly coloured cyan / purple pixels in the middle of the crop (the bottle body)."""
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    body = img[int(h * 0.30):int(h * 0.85), int(w * 0.20):int(w * 0.80)]   # skip collar, floor and edges
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    coloured = (S > 70) & (V > 50)
    cyan = coloured & (H >= CYAN_HUE[0]) & (H <= CYAN_HUE[1])
    purple = coloured & (H >= PURPLE_HUE[0]) & (H <= PURPLE_HUE[1])
    return float(cyan.mean()), float(purple.mean())


def colours_per_id(run_dir, crops, min_frac):
    rows = []
    for gid, grp in crops.groupby("global_id"):
        fr = [colour_of_crop(os.path.join(run_dir, p.replace("\\", os.sep))) for p in grp.crop_path]
        fr = [f for f in fr if f is not None]
        if not fr:
            rows.append((gid, "unknown", np.nan, np.nan))
            continue
        cyan, purple = np.median([f[0] for f in fr]), np.median([f[1] for f in fr])
        colour = "cyan" if cyan >= min_frac and cyan >= purple else ("purple" if purple >= min_frac else "black")
        rows.append((gid, colour, round(cyan, 3), round(purple, 3)))
    return pd.DataFrame(rows, columns=["global_id", "our_color", "cyan_fraction", "purple_fraction"])


def norm_gt_colour(c):
    c = str(c).strip().lower()
    if c.startswith("cyan"):          # e.g. 'cyan-red'
        return "cyan"
    return c if c in ("black", "cyan", "purple") else "other"


def align(ours, gt, weak_ours, gt_skip_cost, match=2.0, mismatch=-3.0, skip=-2.0, skip_weak=-0.5):
    """Needleman-Wunsch alignment of two colour sequences. Returns list of (i_ours, j_gt) pairs.

    weak_ours[i]: our bottle i is probably spurious/partial, so leaving it unmatched is cheap.
    gt_skip_cost[i]: cost of leaving an Excel bottle unmatched right before our bottle i (i == len(ours): after
                  the last one). Cheap where there is an unusually long pause in our timeline (a bottle we missed
                  most likely belongs THERE), a bit more expensive at the very start/end, full price elsewhere.
                  This pins down where in a long run of same-coloured bottles a missed bottle was.
    """
    n, m = len(ours), len(gt)
    S = np.zeros((n + 1, m + 1))
    P = np.zeros((n + 1, m + 1), dtype=np.int8)        # 0 diag, 1 skip ours, 2 skip gt
    for i in range(1, n + 1):
        S[i, 0] = S[i - 1, 0] + (skip_weak if weak_ours[i - 1] else skip)
        P[i, 0] = 1
    S[0, 1:] = np.arange(1, m + 1) * gt_skip_cost[0]
    P[0, 1:] = 2
    for i in range(1, n + 1):
        si = skip_weak if weak_ours[i - 1] else skip
        sg = gt_skip_cost[i]                           # Excel row j unmatched, placed after our bottle i-1
        for j in range(1, m + 1):
            s_diag = S[i - 1, j - 1] + (match if ours[i - 1] == gt[j - 1] else mismatch)
            s_up, s_left = S[i - 1, j] + si, S[i, j - 1] + sg
            best = max(s_diag, s_up, s_left)
            S[i, j] = best
            P[i, j] = 0 if best == s_diag else (1 if best == s_up else 2)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if P[i, j] == 0:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif P[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="output folder of multicam_ids.py (has bottles.csv, crops_index.csv, crops/)")
    ap.add_argument("ground_truth", help="ground-truth Excel file of the same recording")
    ap.add_argument("--out", default="match.csv")
    ap.add_argument("--min-color-frac", type=float, default=0.15,
                    help="fraction of coloured pixels needed to call a bottle cyan/purple (default 0.15)")
    ap.add_argument("--make-dataset", metavar="DIR", help="also copy matched crops into DIR/<split>/<OK|NOK>/")
    ap.add_argument("--split", choices=["trainval", "test"], default="trainval")
    a = ap.parse_args()

    bottles = pd.read_csv(os.path.join(a.run_dir, "bottles.csv"))
    crops = pd.read_csv(os.path.join(a.run_dir, "crops_index.csv"))
    gt = pd.read_excel(a.ground_truth)
    gt = gt[gt["Primagaz_status"].notna()].reset_index(drop=True)
    gt["gt_color"] = gt["color"].map(norm_gt_colour)

    col = colours_per_id(a.run_dir, crops, a.min_color_frac)
    ours = bottles.merge(col, on="global_id", how="left")
    ours["dur"] = ours.end_s - ours.start_s
    weak = ((ours.n_cameras == 1) | (ours.dur < 1.5)).tolist()   # likely partial / spurious IDs: cheap to skip

    # long pause before a bottle (compared with the usual spacing) = probably a bottle we missed there
    strong = ours[[not w for w in weak]]
    mid = ((ours.start_s + ours.end_s) / 2).to_numpy()
    usual = np.median(np.diff((strong.start_s + strong.end_s).to_numpy() / 2)) if len(strong) > 2 else np.inf
    gt_skip_cost = ([-1.0] + [-0.5 if mid[i] - mid[i - 1] > 1.6 * usual else -2.0 for i in range(1, len(ours))]
                    + [-1.0])

    pairs = align(ours.our_color.tolist(), gt.gt_color.tolist(), weak, gt_skip_cost)
    gt_cols = ["id", "Primagaz_status", "gt_color", "color", "year", "tarra", "Pr_Tare_KG"]
    gt_cols = [c for c in gt_cols if c in gt.columns]
    rows = []
    matched = {i: j for i, j in pairs}
    for i, r in ours.iterrows():
        row = {"global_id": r.global_id, "n_cameras": r.n_cameras, "start_s": r.start_s, "our_color": r.our_color,
               "cyan_fraction": r.cyan_fraction}
        if i in matched:
            g = gt.iloc[matched[i]]
            row.update({"gt_row": matched[i], "gt_id": g.get("id"), "status": str(g["Primagaz_status"]).strip().upper(),
                        "gt_color": g["gt_color"], "color_agrees": r.our_color == g["gt_color"],
                        "year": g.get("year"), "tarra": g.get("tarra"), "Pr_Tare_KG": g.get("Pr_Tare_KG")})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(a.out, index=False)

    m = res[res.gt_row.notna()] if "gt_row" in res else res.iloc[0:0]
    unmatched_ours = res[res.get("gt_row").isna()].global_id.tolist() if "gt_row" in res else res.global_id.tolist()
    unmatched_gt = sorted(set(range(len(gt))) - set(matched.values()))
    print(f"Our IDs: {len(ours)} | Excel bottles: {len(gt)} | matched: {len(m)}")
    print(f"Colour agreement on matched bottles: {m.color_agrees.mean():.1%} "
          f"({int(m.color_agrees.sum())}/{len(m)})")
    print("Our colours:", ours.our_color.value_counts().to_dict(), "| Excel colours:", gt.gt_color.value_counts().to_dict())
    print("Unmatched global IDs:", unmatched_ours)
    print("Unmatched Excel rows (id):", [gt.iloc[j].get("id") for j in unmatched_gt])
    bad = m[~m.color_agrees.astype(bool)]
    if len(bad):
        print("Colour disagreements (check these crops):")
        print(bad[["global_id", "gt_id", "our_color", "gt_color", "cyan_fraction"]].to_string(index=False))
    print(f"Saved {a.out}")

    if a.make_dataset:
        n = 0
        for k, (_, r) in enumerate(m.sort_values("global_id").iterrows()):
            split = "test" if a.split == "test" else ("val" if k % 5 == 4 else "train")
            status = r.status if r.status in ("OK", "NOK") else None
            if status is None:
                continue
            d = os.path.join(a.make_dataset, split, status)
            os.makedirs(d, exist_ok=True)
            tag = os.path.basename(os.path.normpath(a.run_dir))
            for p in crops[crops.global_id == r.global_id].crop_path:
                src = os.path.join(a.run_dir, p.replace("\\", os.sep))
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(d, f"{tag}_ID{int(r.global_id):03d}_{os.path.basename(src)}"))
                    n += 1
        print(f"Copied {n} crops into {a.make_dataset}/ ({a.split})")


if __name__ == "__main__":
    main()
