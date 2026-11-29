"""
Turn the CVAT export of the print/sticker labels into a YOLO dataset and train the print detector.

The split is by BOTTLE (all crops of one bottle in the same split), 80% train / 20% val.
Works with "Ultralytics YOLO Oriented Bounding Boxes 1.0" (rotated boxes -> OBB model, best for tilted text)
and "Ultralytics YOLO Detection 1.0" (normal boxes), and with the older "YOLO 1.1" export.

Usage:
    python train_print.py datasets/cvat_print_export --out datasets/print --epochs 80 --name print_det
Result: runs/<obb|detect>/print_det/weights/best.pt  ->  ocr_read.py ... --print-model <that file>
"""
import argparse
import random
import re
import shutil
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
BOTTLE_RE = re.compile(r"^(.*_ID\d{3})_")


def class_names(export_dir):
    for p in export_dir.rglob("data.yaml"):
        names = yaml.safe_load(open(p)).get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            return list(names)
    for p in export_dir.rglob("obj.names"):
        names = [l.strip() for l in open(p) if l.strip()]
        if names:
            return names
    raise SystemExit(f"No class names (data.yaml / obj.names) found in {export_dir}")


def label_of(img):
    same = img.with_suffix(".txt")
    if same.exists():
        return same
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            cand = Path(*parts).with_suffix(".txt")
            return cand if cand.exists() else None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", help="unzipped CVAT export folder(s)")
    ap.add_argument("--out", default="datasets/print")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="print_det")
    ap.add_argument("--model", help="start weights (default: yolo26n-obb.pt for rotated boxes, yolo26n.pt otherwise)")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()

    names = class_names(Path(a.exports[0]))
    imgs = [p for e in a.exports for p in Path(e).rglob("*") if p.suffix.lower() in IMG_EXT]
    groups = {}
    obb = False
    for im in imgs:
        m = BOTTLE_RE.match(im.stem)
        groups.setdefault(m.group(1) if m else im.stem, []).append(im)
        lab = label_of(im)
        if lab and any(len(l.split()) == 9 for l in open(lab)):
            obb = True                                       # class + 4 corner points = oriented box
    keys = sorted(groups)
    random.Random(0).shuffle(keys)
    n_val = max(1, round(len(keys) * a.val))
    split_of = {k: ("val" if i < n_val else "train") for i, k in enumerate(keys)}

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    counts = {"train": [0, 0], "val": [0, 0]}
    for k, ims in groups.items():
        sp = split_of[k]
        for im in ims:
            (out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
            shutil.copy2(im, out / "images" / sp / im.name)
            lab = label_of(im)
            text = open(lab).read() if lab else ""
            (out / "labels" / sp / (im.stem + ".txt")).write_text(text)
            counts[sp][0] += 1
            counts[sp][1] += len([l for l in text.splitlines() if l.strip()])
    yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                    "names": {i: n for i, n in enumerate(names)}}, open(out / "data.yaml", "w"))
    print(f"Classes {names} | {'rotated' if obb else 'normal'} boxes")
    for sp, (ni, nb) in counts.items():
        print(f"  {sp:5s}: {ni} images, {nb} boxes")
    if a.prepare_only:
        return

    from ultralytics import YOLO
    model = YOLO(a.model or ("yolo26n-obb.pt" if obb else "yolo26n.pt"))
    model.train(data=str((out / "data.yaml").resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                workers=a.workers, name=a.name, patience=20)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    m = YOLO(best).val(data=str((out / "data.yaml").resolve()), verbose=False)
    print(f"\nVAL: P {m.box.mp:.3f} | R {m.box.mr:.3f} | mAP50 {m.box.map50:.3f} | mAP50-95 {m.box.map:.3f}")
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()