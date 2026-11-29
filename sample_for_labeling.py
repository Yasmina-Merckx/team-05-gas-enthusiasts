"""
Pick bottle crops for labelling the tare/year PRINT (and the STICKER) in CVAT.

It takes crops from the middle of each bottle's stop (bottle still and sharp), one camera per bottle so the
set covers many different bottles, and spreads them over all runs (sessions) and cameras.

Usage:
    python sample_for_labeling.py multicam_14_43_c25 multicam_14_55_c25 --n 240 --out label_print

Then in CVAT: one task with all images of label_print, labels `print` and `sticker`.
  print   = the inkjet line with tare + year (e.g. "10.8 KG 2039 P15Y"), one box around the whole line,
            rotated so it follows the text (rotated rectangle). Also when it is faint, as long as you can see it.
  sticker = the propane/butane sticker (its numbers are net weight, never the tare).
  Leave images without visible print unlabelled: they teach the model when there is nothing.
Export: "Ultralytics YOLO Oriented Bounding Boxes 1.0" (rotated boxes) or "Ultralytics YOLO Detection 1.0".
"""
import argparse
import os
import random
import shutil

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", help="multicam_ids.py output folders (with crops_index.csv)")
    ap.add_argument("--n", type=int, default=240, help="number of crops in total (default 240)")
    ap.add_argument("--out", default="label_print")
    ap.add_argument("--middle", type=float, default=0.6, help="middle part of each stop to sample from (default 0.6)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    per_run = a.n // len(a.run_dirs)
    rows = []
    for run in a.run_dirs:
        tag = os.path.basename(os.path.normpath(run))
        c = pd.read_csv(os.path.join(run, "crops_index.csv")).sort_values(["global_id", "camera", "frame"])
        n = c.groupby(["global_id", "camera"]).frame.transform("size")
        pos = (c.groupby(["global_id", "camera"]).cumcount() + 0.5) / n
        c = c[(pos - 0.5).abs() <= a.middle / 2]
        cams = sorted(c.camera.unique())
        bottles = sorted(c.global_id.unique())
        rng.shuffle(bottles)
        k = 0
        for i, gid in enumerate(bottles):
            if k >= per_run:
                break
            cam = cams[i % len(cams)]                          # rotate cameras so all views are covered
            g = c[(c.global_id == gid) & (c.camera == cam)]
            if g.empty:
                g = c[c.global_id == gid]
            r = g.iloc[rng.randrange(len(g))]
            src = os.path.join(run, r.crop_path.replace("\\", os.sep))
            if not os.path.exists(src):
                continue
            name = f"{tag}_ID{int(gid):03d}_{r.camera}_f{int(r.frame):06d}.jpg"
            shutil.copy2(src, os.path.join(a.out, name))
            rows.append({"file": name, "run": tag, "global_id": gid, "camera": r.camera, "frame": r.frame})
            k += 1
        print(f"{tag}: {k} crops")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "_sample_list.csv"), index=False)
    print(f"Saved {len(rows)} crops to {a.out}/  (list: {a.out}/_sample_list.csv)")


if __name__ == "__main__":
    main()