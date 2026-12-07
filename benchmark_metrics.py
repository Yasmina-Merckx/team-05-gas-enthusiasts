"""
WS8 benchmark: apply our push/fill decision to every bottle of a recording and compute the 3 ranking metrics.

Decision per bottle (our full application):
    PUSH  if the classifier says NOK, or the year is unreadable (only WITHOUT --year-optional),
          or the year is before 2025, or the tare is unreadable
    FILL  otherwise, with the tare that OCR read
    run_pipeline.py passes --year-optional, so there an unreadable year alone does NOT push (same rule as decide.py).
    A bottle in the Excel that our tracker never identified cannot be checked, so it counts as PUSH.

Metrics (slides WS8):
  1. Dangerously overfilled bottles (weight 3): FILLED and OCR tare more than 0.5 kg ABOVE the lector's tare
     (the filler then adds that much extra gas). Reported as a count and as % of all bottles presented.
     When the lector wrote '?', the Primagaz tare (Pr_Tare_KG) is used; if both are missing it is listed as unknown.
  2. Push F3 (weight 2): positive class = bottles the operator pushed (Primagaz_status NOK);
     F_beta with beta=3, so recall counts 9x more than precision.
  3. RMSE tare (weight 1): in grams, over the bottles the AI would FILL (WS9 rule), vs the lector's tare
     (else Primagaz's); also printed for all bottles with a read tare.
Also printed: how our global IDs and the Excel rows were matched (WS9: explain bottles seen vs ground truth),
the fill rate, the 'lazy pusher' reference (push everything), and the NOK bottles the AI would fill.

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
    ap.add_argument("--sweep", action="store_true",
                    help="also print the metrics for a range of classifier thresholds (only on validation data)")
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
    d["op_push"] = d.status.astype(str).str.upper().eq("NOK")
    lect, prim = num(d.tarra), num(d.Pr_Tare_KG)
    ref = lect.fillna(prim)                                     # tare reference: lector, else Primagaz
    d["tare_ref"] = ref
    d["tare_err_kg"] = (ot - ref).round(3)                      # avoid 16.7 - 16.2 = 0.50000000001

    # ---- bottle accounting: our IDs vs the Excel (slide WS9: explain the difference) ----
    n_missing, missing_op_push, notes = 0, 0, []
    m_all = pd.read_csv(a.match)
    extra = m_all[m_all.gt_row.isna()].global_id.tolist()
    if extra:
        notes.append(f"{len(extra)} of our IDs have no Excel row (partial/spurious tracks): {extra} -> not scored")
    if a.excel:
        g = pd.read_excel(a.excel)
        g = g[g.Primagaz_status.notna()].reset_index(drop=True)
        linked = set(m.gt_row.astype(int))
        unl = g[~g.index.isin(linked)]
        placeholder = num(unl.get("year")).eq(1900)
        if placeholder.any():
            notes.append(f"{int(placeholder.sum())} Excel rows not in the video (placeholders, year 1900), ids "
                         f"{unl[placeholder]['id'].tolist()} -> not scored")
        miss = unl[~placeholder]
        n_missing = len(miss)
        missing_op_push = int(miss.Primagaz_status.astype(str).str.upper().eq("NOK").sum())
        if n_missing:
            notes.append(f"{n_missing} Excel bottles never identified by us, ids {miss['id'].tolist()} -> counted as PUSH")
        notes.insert(0, f"Excel bottles: {len(g)} | our global IDs: {len(m_all)} | linked: {len(d)}")
    n_total = len(d) + n_missing

    def score(threshold, use_cls=True):
        reasons = []
        for p_nok, y, t in zip(d.p_nok, oy, ot):
            r = []
            if use_cls and p_nok >= threshold:
                r.append("classifier NOK")
            if y != y and not a.year_optional:
                r.append("year unreadable")
            elif y == y and y < 2025:
                r.append("year < 2025")
            if t != t:
                r.append("tare unreadable")
            reasons.append("; ".join(r))
        reason = pd.Series(reasons, index=d.index)
        push = reason != ""
        filled = ~push
        danger = filled & (d.tare_err_kg > 0.5)
        tp = int((push & d.op_push).sum()) + missing_op_push
        fp = int((push & ~d.op_push).sum()) + (n_missing - missing_op_push)
        fn = int((~push & d.op_push).sum())
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f3 = 10 * prec * rec / max(1e-9, 9 * prec + rec)

        def rmse(mask, ref_):
            e = (ot - ref_)[mask & ot.notna() & ref_.notna()] * 1000
            return (float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")), int(len(e))
        return dict(reason=reason, push=push, filled=filled, danger=danger, tp=tp, fp=fp, fn=fn, prec=prec, rec=rec,
                    f3=f3, rmse_filled=rmse(filled, ref), rmse_filled_prim=rmse(filled, prim),
                    rmse_read=rmse(pd.Series(True, index=d.index), ref), unknown=filled & ref.isna())

    r = score(a.threshold, not a.no_classifier)
    n_op = int(d.op_push.sum()) + missing_op_push
    lazy_prec = n_op / max(1, n_total)
    lazy_f3 = 10 * lazy_prec / max(1e-9, 9 * lazy_prec + 1)

    print(f"\n===== Benchmark: {a.name} =====")
    for n in notes:
        print("  " + n)
    print(f"Bottles scored: {n_total} | AI fills {int(r['filled'].sum())} ({r['filled'].sum() / max(1, n_total):.0%}), "
          f"pushes {int(r['push'].sum()) + n_missing} | operator pushed {n_op}")
    print(f"\n1. Dangerously overfilled bottles (> 0.5 kg): {int(r['danger'].sum())}  "
          f"({r['danger'].sum() / max(1, n_total):.1%} of {n_total})   [filled with unknown reference tare: "
          f"{int(r['unknown'].sum())}]")
    print(f"2. Push F3: {r['f3']:.3f}   (precision {r['prec']:.2f} = {r['tp']}/{r['tp'] + r['fp']}, recall "
          f"{r['rec']:.2f} = {r['tp']}/{r['tp'] + r['fn']})   | lazy pusher (push all): F3 {lazy_f3:.3f}")
    rf, nf = r["rmse_filled"]
    rp, npf = r["rmse_filled_prim"]
    ra, na = r["rmse_read"]
    print(f"3. RMSE tare on FILLED bottles: {rf:.0f} g (n={nf}, lector/else Primagaz), {rp:.0f} g vs Primagaz "
          f"(n={npf})   [all bottles with a read tare: {ra:.0f} g, n={na}]")
    print("\nWhy bottles were pushed:")
    for k, v in r["reason"][r["push"]].str.split("; ").explode().value_counts().items():
        print(f"   {k:16s} {v}")
    if r["danger"].any():
        print("\nDangerous fills:")
        print(d[r["danger"]][["global_id", "ocr_tare", "tarra", "Pr_Tare_KG", "tare_err_kg"]].to_string(index=False))
    missed = d[~r["push"] & d.op_push]
    if len(missed):
        print("\nOperator pushed, AI filled (missed NOK):")
        print(missed[["global_id", "p_nok", "ocr_year", "ocr_tare", "year", "tarra"]].to_string(index=False))

    if a.sweep and not a.no_classifier:
        print("\nThreshold sweep (classifier P(NOK)); choose on a VALIDATION recording, never on the test set:")
        print("   threshold | dangerous | F3    | recall | AI pushes | fills | RMSE filled")
        for t in [0.05, 0.1, 0.15, 0.184, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 1.01]:
            q = score(t)
            print(f"   {t:9.3f} | {int(q['danger'].sum()):9d} | {q['f3']:.3f} | {q['rec']:.2f}   | "
                  f"{int(q['push'].sum()) + n_missing:9d} | {int(q['filled'].sum()):5d} | {q['rmse_filled'][0]:.0f} g")

    out = f"decisions_{a.name}.csv"
    d.assign(ai_push=r["push"], reason=r["reason"])[
        ["global_id", "gt_id", "status", "p_nok", "ocr_year", "ocr_tare", "year", "tarra", "Pr_Tare_KG",
         "ai_push", "reason", "tare_err_kg"]].to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()