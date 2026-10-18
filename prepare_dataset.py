"""
Turn one or more CVAT exports into a YOLO training set with an honest train/val split.

Works with both CVAT export formats:
  - "Ultralytics YOLO Detection 1.0"  (images/..., labels/..., data.yaml)
  - "YOLO 1.1"                         (obj_train_data/*.jpg + *.txt, obj.names)

Usage (from the repo folder):
    python prepare_dataset.py datasets/cvat_export
    python prepare_dataset.py datasets/export_front datasets/export_back --out datasets/primagaz --val 0.2

How the split works (default 70 / 15 / 15):
  - Frames named <video>_f<frame number>.jpg (made by extract_frames.py) are grouped per video and
    sorted by time: the first 70% of each video goes to train, the next 15% to val, the last 15% to
    test. Neighbouring frames of the same bottle therefore never end up in two different splits.
  - The script prints, per video, the frame number where the test part starts. Everything in the
    video after that frame is footage the model never trained on: use it as the tracking test clip.
  - Other images (e.g. the NOK pictures) are split randomly with the same fractions and a fixed seed.
  - Use --test 0 for only train/val.
"""
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRAME_RE = re.compile(r"^(?P<video>.+)_f(?P<idx>\d+)$")


def read_class_names(export_dir):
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
    return None


def find_label(img):
    """Label file next to the image (YOLO 1.1) or in the matching labels/ folder (Ultralytics)."""
    same_dir = img.with_suffix(".txt")
    if same_dir.exists():
        return same_dir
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
    ap.add_argument("--out", default="datasets/primagaz", help="output dataset folder")
    ap.add_argument("--val", type=float, default=0.15, help="validation fraction (default 0.15)")
    ap.add_argument("--test", type=float, default=0.15, help="test fraction (default 0.15, 0 = no test split)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names, items = None, {}
    for e in args.exports:
        e = Path(e)
        n = read_class_names(e)
        if n and names and n != names:
            raise SystemExit(f"Class names differ between exports: {names} vs {n}. Use the same CVAT label.")
        names = names or n
        for img in e.rglob("*"):
            if img.suffix.lower() in IMG_EXT:
                if img.stem in items:
                    print(f"  ! duplicate image name {img.name}, keeping the first one")
                    continue
                items[img.stem] = (img, find_label(img))

    if not items:
        raise SystemExit("No images found. Check the folder you passed.")
    names = names or ["gas_bottle"]
    if len(names) != 1:
        print(f"  ! {len(names)} classes found: {names}. Expected one class (gas_bottle).")

    # group video frames per video; everything else goes to 'other'
    videos, other = defaultdict(list), []
    for stem in items:
        m = FRAME_RE.match(stem)
        (videos[m["video"]].append((int(m["idx"]), stem)) if m else other.append(stem))

    def split_sizes(n):
        n_test = round(n * args.test)
        n_val = round(n * args.val)
        if n >= 3 and args.val > 0:
            n_val = max(1, n_val)
        if n >= 3 and args.test > 0:
            n_test = max(1, n_test)
        return n - n_val - n_test, n_val, n_test

    split, test_starts = {}, {}
    for vid, frames in videos.items():
        frames.sort()
        n_train, n_val, n_test = split_sizes(len(frames))
        for k, (idx, stem) in enumerate(frames):
            if k < n_train:
                split[stem] = "train"
            elif k < n_train + n_val:
                split[stem] = "val"
            else:
                split[stem] = "test"
                test_starts.setdefault(vid, idx)
        if n_test == 0:
            test_starts[vid] = None
    rng = random.Random(args.seed)
    rng.shuffle(other)
    n_train, n_val, n_test = split_sizes(len(other))
    for k, stem in enumerate(other):
        split[stem] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    stats = defaultdict(lambda: {"images": 0, "boxes": 0, "empty": 0})
    missing = 0
    for stem, (img, lab) in items.items():
        s = split[stem]
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out / "images" / s / img.name)
        lines = [l for l in open(lab).read().splitlines() if l.strip()] if lab else []
        missing += lab is None
        (out / "labels" / s / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        group = FRAME_RE.match(stem)["video"] if FRAME_RE.match(stem) else "other images"
        for key in (s, f"{s} | {group}"):
            stats[key]["images"] += 1
            stats[key]["boxes"] += len(lines)
            stats[key]["empty"] += not lines

    data_yaml = out / "data.yaml"
    cfg = {"path": str(out.resolve()), "train": "images/train", "val": "images/val"}
    if (out / "images" / "test").exists():
        cfg["test"] = "images/test"
    cfg["names"] = {i: n for i, n in enumerate(names)}
    yaml.safe_dump(cfg, open(data_yaml, "w"), sort_keys=False)

    import json
    (out / "test_starts.json").write_text(json.dumps(test_starts, indent=2))

    print(f"\nClasses: {names}")
    for key in sorted(stats):
        v = stats[key]
        indent = "    " if "|" in key else ""
        print(f"{indent}{key:45} {v['images']:4} images  {v['boxes']:5} boxes  {v['empty']:4} without boxes")
    if missing:
        print(f"\n  ! {missing} images had no label file and were saved as 'no bottle'. "
              "If those frames do show bottles, they were not labeled in CVAT.")
    if any(v is not None for v in test_starts.values()):
        print("\nTest footage starts at (frame number in the original video):")
        for vid, idx in sorted(test_starts.items()):
            print(f"    {vid:45} frame {idx}")
        print("  Saved in test_starts.json; cut_test_clips.py uses it to make the tracking test clips.")
    print(f"\nDataset ready: {data_yaml}")


if __name__ == "__main__":
    main()