"""
The decision the filling line needs, WITHOUT any ground truth: PUSH or FILL for every bottle (global ID).

    PUSH  if the classifier says NOK (P(NOK) >= threshold, side cameras only),
          or OCR read a re-certification year before 2025,
          or OCR could not read the tare (the filler needs it)
    FILL  otherwise, with the tare OCR read
An unreadable year alone does not push (Primagaz also fills those, WS8 slide 19); --strict-year changes that.

Input: the multicam_ids.py folder (bottles.csv + crops) and the ocr_read.py result. No Excel needed.
Output: decisions_<name>.csv  global_id, start_s, end_s, p_nok, ocr_year, ocr_tare, decision, reason
        This file feeds render_demo.py (video) and benchmark_metrics.py --cls-scores (evaluation, if an Excel exists).

Usage:
    python decide.py --run-dir multicam_13_32_c25 --ocr ocr_13_32.csv --cls-weights runs\\classify\\primagaz_cls_v1\\weights\\best.pt --name 13_32
"""
import argparse
import os

import numpy as np
import pandas as pd

from benchmark_metrics import classifier_scores, num


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="multicam_ids.py output folder")
    ap.add_argument("--ocr", required=True, help="ocr_read.py output CSV")
    ap.add_argument("--cls-weights", help="classifier best.pt (leave out: OCR rules only)")
    ap.add_argument("--threshold", type=float, default=0.184, help="P(NOK) threshold, chosen on validation")
    ap.add_argument("--cls-exclude", default="top", help="cameras the classifier must not see (default: top)")
    ap.add_argument("--strict-year", action="store_true", help="also push when the year is unreadable")
    ap.add_argument("--name", default="run")
    a = ap.parse_args()

    d = pd.read_csv(os.path.join(a.run_dir, "bottles.csv"))[["global_id", "start_s", "end_s"]]
    o = pd.read_csv(a.ocr)[["global_id", "ocr_year", "ocr_tare"]]
    d = d.merge(o, on="global_id", how="left")
    if a.cls_weights:
        excl = tuple(x for x in a.cls_exclude.split(",") if x)
        d = d.merge(classifier_scores(a.run_dir, a.cls_weights, exclude=excl), on="global_id", how="left")
    else:
        d["p_nok"] = np.nan

    oy, ot = num(d.ocr_year), num(d.ocr_tare)
    decision, reason = [], []
    for p, y, t in zip(d.p_nok, oy, ot):
        r = []
        if p == p and p >= a.threshold:
            r.append("classifier NOK")
        if y == y and y < 2025:
            r.append("year < 2025")
        elif y != y and a.strict_year:
            r.append("year unreadable")
        if t != t:
            r.append("tare unreadable")
        reason.append("; ".join(r))
        decision.append("PUSH" if r else "FILL")
    d["decision"], d["reason"] = decision, reason
    out = f"decisions_{a.name}.csv"
    d.to_csv(out, index=False)

    n = len(d)
    fill = int((d.decision == "FILL").sum())
    print(f"{n} bottles: FILL {fill} ({fill / max(1, n):.0%}), PUSH {n - fill}")
    for k, v in d[d.decision == "PUSH"].reason.str.split("; ").explode().value_counts().items():
        print(f"   {k:16s} {v}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()