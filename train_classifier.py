"""
Train the OK/NOK bottle classifier (YOLO26n-cls) on the dataset made by match_logfile.py and evaluate it
PER BOTTLE (not per crop), the way it would be used on the line.

  datasets/cls/{train,val,test}/{OK,NOK}/<run>_ID###_<camera>_f######.jpg

Steps:
  1. (optional) --oversample K: NOK train crops are copied K times into datasets/cls_bal, because there are
     ~10x more OK bottles than NOK. val/test stay untouched.
  2. Fine-tune yolo26n-cls (ImageNet-pretrained).
  3. Every crop gets P(NOK). One bottle = all its crops (3 cameras x N frames) -> bottle score = mean
     (or max) of its crops.
  4. The threshold is chosen on VAL (best TPR - FPR, or --max-fpr: cap the false alarms), never on test.
  5. Test is scored once with that threshold and compared with the "always OK" baseline.

Usage:
    python train_classifier.py datasets/cls --epochs 30 --oversample 5 --name primagaz_cls_v1
    python train_classifier.py datasets/cls --weights runs/classify/primagaz_cls_v1/weights/best.pt --max-fpr 0.1  # eval only
"""
import argparse
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd

BOTTLE_RE = re.compile(r"^(.*_ID\d{3})_")


def make_balanced(src, dst, k):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    for split in ("train", "val", "test"):
        for cls in ("OK", "NOK"):
            files = glob.glob(os.path.join(src, split, cls, "*.jpg"))
            d = os.path.join(dst, split, cls)
            os.makedirs(d, exist_ok=True)
            reps = k if (split == "train" and cls == "NOK") else 1
            for f in files:
                base = os.path.basename(f)
                for r in range(reps):
                    shutil.copy2(f, os.path.join(d, base if r == 0 else f"dup{r}_{base}"))
    return dst


def crop_scores(model, root, split, batch):
    """P(NOK) for every crop of a split."""
    nok_idx = [i for i, n in model.names.items() if n == "NOK"][0]
    rows = []
    for cls in ("OK", "NOK"):
        files = sorted(glob.glob(os.path.join(root, split, cls, "*.jpg")))
        for i in range(0, len(files), batch):
            chunk = files[i:i + batch]
            for f, r in zip(chunk, model.predict(chunk, verbose=False, imgsz=model.overrides.get("imgsz", 224))):
                rows.append({"file": os.path.basename(f), "true": cls, "p_nok": float(r.probs.data[nok_idx])})
    return pd.DataFrame(rows)


def per_bottle(df, vote):
    df = df.copy()
    df["bottle"] = df.file.map(lambda f: BOTTLE_RE.match(f).group(1) if BOTTLE_RE.match(f) else f)
    agg = "max" if vote == "max" else "mean"
    return df.groupby("bottle").agg(true=("true", "first"), p_nok=("p_nok", agg), n_crops=("file", "size")).reset_index()


def auroc(y, s):
    """Probability that a random NOK bottle scores higher than a random OK bottle."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def pick_threshold(b, max_fpr=None):
    y, s = (b.true == "NOK").to_numpy().astype(int), b.p_nok.to_numpy()
    if max_fpr is not None:
        # lowest threshold that keeps false alarms on the val OK bottles <= max_fpr (uses the many OK bottles,
        # so it is stable even when val has only a few NOK bottles)
        ok = np.sort(s[y == 0])
        k = int(np.floor(max_fpr * len(ok)))          # number of OK bottles we allow above the threshold
        return float(ok[len(ok) - k - 1]) + 1e-6 if k < len(ok) else 0.0
    best_t, best_j = 0.5, -1
    for t in np.unique(s):
        pred = s >= t
        tpr = (pred & (y == 1)).sum() / max(1, (y == 1).sum())
        fpr = (pred & (y == 0)).sum() / max(1, (y == 0).sum())
        if tpr - fpr > best_j:
            best_j, best_t = tpr - fpr, float(t)
    return best_t


def table(name, b, ts=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    y, s = (b.true == "NOK").to_numpy().astype(int), b.p_nok.to_numpy()
    print(f"\n== {name}: trade-off per threshold (for the report, NOT for choosing)")
    print("   threshold | NOK caught | false alarms | accuracy")
    for t in ts:
        p = s >= t
        print(f"   {t:9.2f} | {int((p & (y == 1)).sum()):4d}/{int(y.sum()):<5d} | {int((p & (y == 0)).sum()):5d}/{int((y == 0).sum()):<6d} | {(p == (y == 1)).mean():.1%}")


def report(name, b, t):
    y, s = (b.true == "NOK").to_numpy().astype(int), b.p_nok.to_numpy()
    pred = (s >= t).astype(int)
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    fp, tn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 0)).sum())
    n = len(y)
    print(f"\n== {name}: {n} bottles ({int(y.sum())} NOK) | threshold {t:.3f}")
    print(f"   accuracy        {(tp + tn) / n:.1%}   (always-OK baseline {(n - y.sum()) / n:.1%})")
    print(f"   NOK recall      {tp}/{tp + fn}  = {tp / max(1, tp + fn):.1%}   <- NOK bottles pushed out")
    print(f"   NOK precision   {tp}/{tp + fp}  = {tp / max(1, tp + fp):.1%}   <- push-outs that were really NOK")
    print(f"   false alarms    {fp}/{fp + tn} OK bottles pushed out")
    print(f"   AUROC           {auroc(y, s):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="dataset folder with train/val/test/{OK,NOK}")
    ap.add_argument("--weights", help="skip training, evaluate these weights")
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--oversample", type=int, default=1, help="copy NOK train crops K times (default 1 = off)")
    ap.add_argument("--vote", choices=["mean", "max"], default="mean", help="crop scores -> bottle score")
    ap.add_argument("--max-fpr", type=float, help="choose the threshold so at most this share of val OK bottles is "
                    "pushed out (e.g. 0.1). Default: best TPR-FPR")
    ap.add_argument("--name", default="primagaz_cls")
    a = ap.parse_args()

    from ultralytics import YOLO

    data = a.data
    if a.weights:
        weights = a.weights
    else:
        if a.oversample > 1:
            data = make_balanced(a.data, os.path.normpath(a.data) + "_bal", a.oversample)
            print(f"Balanced copy: {data} (NOK train x{a.oversample})")
        model = YOLO(a.model)
        model.train(data=os.path.abspath(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    workers=a.workers, name=a.name, patience=10)
        weights = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
        print("Best weights:", weights)

    model = YOLO(weights)
    model.overrides["imgsz"] = a.imgsz
    val = per_bottle(crop_scores(model, a.data, "val", a.batch), a.vote)
    test = per_bottle(crop_scores(model, a.data, "test", a.batch), a.vote)
    t = pick_threshold(val, a.max_fpr)
    report("VAL (threshold chosen here)", val, t)
    report("TEST (scored once)", test, t)
    table("TEST", test)
    test["pred"] = np.where(test.p_nok >= t, "NOK", "OK")
    test.to_csv("cls_scores_test.csv", index=False)
    print("\nPer-bottle test scores saved to cls_scores_test.csv")


if __name__ == "__main__":
    main()