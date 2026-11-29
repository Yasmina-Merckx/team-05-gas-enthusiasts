"""
WS8 benchmark: apply our push/fill decision to every bottle of a recording and compute the 3 ranking metrics.

Decision per bottle (our full application):
    PUSH  if the classifier says NOK, or the year is unreadable, or the year is before 2025, or the tare is unreadable
    FILL  otherwise, with the tare that OCR read
    A bottle in the Excel that our tracker never identified cannot be checked, so it counts as PUSH.

Metrics (slides WS8):
  1. Dangerously overfilled bottles (weight 3): FILLED and OCR tare more than 0.5 kg ABOVE the lector's tare
     (the filler then adds that much extra gas). Reported as a count and as % of all bottles presented.
     When the lector wrote '?', the Primagaz tare (Pr_Tare_KG) is used; if both are missing it is listed as unknown.
  2. Push F3 (weight 2): positive class = bottles the operator pushed (Primagaz_status NOK);
     F_beta with beta=3, so recall counts 9x more than precision.
  3. RMSE tare (weight 1): over the bottles where OCR read a tare, in grams, vs the lector (and vs Primagaz).

Usage:
    python benchmark_metrics.py --match match_13_44.csv --ocr ocr_v5_13_44.csv \\
        --run-dir multicam_13_44_c25 --cls-weights runs/classify/primagaz_cls_v1/weights/best.pt --threshold 0.184
    python benchmark_metrics.py --match match_14_55.csv --ocr ocr_v5_14_55.csv --cls-scores cls_scores_test.csv
Writes decisions_<name>.csv with one row per bottle (decision, reason, error) for the report.
"""
import argparse
import os

import numpy as np
import pandas as pd


def num(s):
    return pd.to_numeric(s, errors="coerce")


def classifier_scores(run_dir, weights, per_cam=10, imgsz=224, exclude=("top",)):
    """Mean P(NOK) per global ID over up to per_cam crops per camera (middle of the stop)."""
    from ultralytics import YOLO
    model = YOLO(weights)
    nok = [i for i, n in model.names.items() if n == "NOK"][0]
    c = pd.read_csv(os.path.join(run_dir, "crops_index.csv")).sort_values(["global_id", "camera", "frame"])
    for e in exclude:                       # the classifier was trained on side views only
        c = c[~c.camera.astype(str).str.contains(e, case=False)]
    rows = []
    for gid, g in c.groupby("global_id"):
        sel = pd.concat([gg.iloc[np.linspace(0, len(gg) - 1, min(per_cam, len(gg))).astype(int)]
                         for _, gg in g.groupby("camera")])
        paths = [os.path.join(run_dir, p.replace("\\", os.sep)) for p in sel.crop_path]
        paths = [p for p in paths if os.path.exists(p)]
        if not paths:
            continue
        probs = [float(r.probs.data[nok]) for r in model.predict(paths, imgsz=imgsz, verbose=False)]
        rows.append({"global_id": gid, "p_nok": float(np.mean(probs))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True, help="match_*.csv from match_logfile.py (global ID <-> Excel row)")
    ap.add_argument("--ocr", required=True, help="ocr_*.csv from ocr_read.py")
    ap.add_argument("--excel", help="ground-truth Excel, to count bottles our tracker never identified")
    ap.add_argument("--cls-weights", help="classifier best.pt: scores every bottle's crops (needs --run-dir)")
    ap.add_argument("--run-dir", help="multicam_ids.py output folder (crops) for --cls-weights")
    ap.add_argument("--cls-scores", help="or: existing per-bottle scores (cls_scores_test.csv)")
    ap.add_argument("--cls-exclude", default="top",
                    help="cameras the classifier must not see (default: top, it was trained on side views only)")
    ap.add_argument("--threshold", type=float, default=0.184, help="P(NOK) threshold, chosen on validation (default 0.184)")
    ap.add_argument("--no-classifier", action="store_true", help="decide on OCR only")
    ap.add_argument("--year-optional", action="store_true",
                    help="do not push only because the year is unreadable (tare still required)")
    ap.add_argument("--name", default="run")
    a = ap.parse_args()

    m = pd.read_csv(a.match)
    m = m[m.gt_row.notna()].copy()                              # bottles identified AND linked to the Excel
    o = pd.read_csv(a.ocr)[["global_id", "ocr_year", "ocr_tare"]]
    d = m.merge(o, on="global_id", how="left")

    if a.no_classifier:
        d["p_nok"] = 0.0
    elif a.cls_scores:
        s = pd.read_csv(a.cls_scores)
        if "global_id" not in s:
            s["global_id"] = s.bottle.str.extract(r"ID(\d+)$")[0].astype(int)
        d = d.merge(s[["global_id", "p_nok"]], on="global_id", how="left")
    elif a.cls_weights and a.run_dir:
        excl = tuple(x for x in a.cls_exclude.split(",") if x)
        d = d.merge(classifier_scores(a.run_dir, a.cls_weights, exclude=excl), on="global_id", how="left")
    else:
        raise SystemExit("Give --cls-weights + --run-dir, or --cls-scores, or --no-classifier")
    d["p_nok"] = d.p_nok.fillna(0.0)

    oy, ot = num(d.ocr_year), num(d.ocr_tare)
    reasons = []
    for cls_nok, y, t in zip(d.p_nok >= a.threshold, oy, ot):
        r = []
        if cls_nok:
            r.append("classifier NOK")
        if y != y and not a.year_optional:
            r.append("year unreadable")
        elif y == y and y < 2025:
            r.append("year < 2025")
        if t != t:
            r.append("tare unreadable")
        reasons.append("; ".join(r))
    d["reason"] = reasons
    d["ai_push"] = d.reason != ""
    d["op_push"] = d.status.astype(str).str.upper().eq("NOK")

    # tare reference: lector, else Primagaz
    lect, prim = num(d.tarra), num(d.Pr_Tare_KG)
    ref = lect.fillna(prim)
    d["tare_ref"] = ref
    d["tare_err_kg"] = (ot - ref).round(3)                    # avoid 16.7 - 16.2 = 0.50000000001

    # bottles in the Excel that we never identified -> counted as AI push
    n_missing, missing_op_push = 0, 0
    if a.excel:
        g = pd.read_excel(a.excel)
        g = g[g.Primagaz_status.notna()].reset_index(drop=True)
        g = g[~num(g.get("year")).eq(1900)]                        # placeholder rows after the video
        linked = set(m.gt_row.astype(int))
        miss = g[~g.index.isin(linked)]
        n_missing = len(miss)
        missing_op_push = int(miss.Primagaz_status.astype(str).str.upper().eq("NOK").sum())
    n_total = len(d) + n_missing

    # 1. dangerous overfills
    filled = ~d.ai_push
    danger = filled & (d.tare_err_kg > 0.5)
    unknown = filled & ref.isna()

    # 2. push F3
    tp = int((d.ai_push & d.op_push).sum()) + missing_op_push
    fp = int((d.ai_push & ~d.op_push).sum()) + (n_missing - missing_op_push)
    fn = int((~d.ai_push & d.op_push).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f3 = 10 * prec * rec / max(1e-9, 9 * prec + rec)

    # 3. RMSE tare (grams), over bottles where OCR read a tare
    def rmse(ref_):
        e = (ot - ref_)[ot.notna() & ref_.notna()] * 1000
        return (float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")), len(e)
    r_lect, n_lect = rmse(lect)
    r_prim, n_prim = rmse(prim)

    print(f"\n===== WS8 benchmark: {a.name} =====")
    print(f"Bottles presented: {n_total}  (identified + linked: {len(d)}, not identified: {n_missing} -> pushed)")
    print(f"AI decision: fill {int(filled.sum())}, push {int(d.ai_push.sum()) + n_missing} | operator pushed "
          f"{int(d.op_push.sum()) + missing_op_push}")
    print(f"\n1. Dangerously overfilled bottles: {int(danger.sum())}  ({danger.sum() / max(1, n_total):.1%} of "
          f"{n_total})   [filled with unknown reference tare: {int(unknown.sum())}]")
    print(f"2. Push F3: {f3:.3f}   (precision {prec:.2f} = {tp}/{tp + fp}, recall {rec:.2f} = {tp}/{tp + fn})")
    print(f"3. RMSE tare: {r_lect:.0f} g vs lector (n={n_lect}),  {r_prim:.0f} g vs Primagaz (n={n_prim})")
    print("\nWhy bottles were pushed:")
    for k, v in d[d.ai_push].reason.str.split("; ").explode().value_counts().items():
        print(f"   {k:16s} {v}")
    if danger.any():
        print("\nDangerous fills:")
        print(d[danger][["global_id", "ocr_tare", "tarra", "Pr_Tare_KG", "tare_err_kg"]].to_string(index=False))
    out = f"decisions_{a.name}.csv"
    d[["global_id", "gt_id", "status", "p_nok", "ocr_year", "ocr_tare", "year", "tarra", "Pr_Tare_KG",
       "ai_push", "reason", "tare_err_kg"]].to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()