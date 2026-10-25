# WS5: OK/NOK Classification and First OCR on Tracked Gas Bottles

## Overview
WS5 connects our WS3 multi-camera detection and tracking to the OK/NOK classification, and starts OCR on the
tare weight and recertification year.

Every bottle gets **one global ID across the three cameras** (`multicam_ids.py`). That ID is linked to the
operators' ground-truth Excel, and all crops of the bottle (3 cameras × 10 frames) are used together, both to
train and evaluate the classifier and to vote on the OCR result.

Compared with WS4, only the **data preparation** changed: bottles come from our detector instead of brightness
dips, labels are matched by colour sequence instead of by position, and the threshold is chosen on validation
instead of on test. The model type (YOLO26n-cls) is the same.

---

## Hardware & Environment
- **GPU**: NVIDIA GeForce RTX 2070 (8 GB)
- **Software**: Python 3.11.9, PyTorch 2.14.1+cu126, Ultralytics 8.4.175, OpenCV, NumPy, Pandas, openpyxl, EasyOCR

---

## Pipeline

```
        3 camera videos (front, back_left, back_right)
                           │
                           ▼
   multicam_ids.py   →  one global ID per bottle + 10 crops per camera
                           │
                           ▼        ◄── ground-truth Excel
   match_logfile.py  →  global ID ↔ Excel row (colour alignment)
                           │           + dataset datasets/cls/{train,val,test}/{OK,NOK}
              ┌────────────┴────────────┐
              ▼                         ▼
   train_classifier.py            ocr_read.py
   OK/NOK per bottle              year + tare per bottle
```

---

## Files

| File | What it does | Output |
|---|---|---|
| `multicam_ids.py` | Detects and tracks bottles per camera, syncs the cameras, gives one global ID per bottle, saves crops | `multicam_<session>/` with `bottles.csv`, `crops/`, `crops_index.csv` |
| `match_logfile.py` | Measures each bottle's colour (black / cyan / purple) and aligns that sequence with the Excel (Needleman–Wunsch), so each global ID gets its OK/NOK label, year and tare. Optionally builds the classification dataset | `match_<session>.csv`, `datasets/cls/` |
| `train_classifier.py` | Trains YOLO26n-cls (NOK oversampled), scores each bottle as the mean P(NOK) over its crops, picks the threshold on validation, scores the test set once | `runs/classify/<name>/`, `cls_scores_test.csv` |
| `ocr_read.py` | EasyOCR on up to 30 crops per bottle (upscaling + CLAHE), parses year (2000–2045) and tare (5.0–30.0 kg), votes per bottle, compares with the Excel | `ocr_<session>.csv` |

---

## How to Run
Run from the repo root, with the virtual environment active.

```bash
pip install -r requirements.txt

# 1. global IDs + crops for both recordings (WS3 detector weights)
python multicam_ids.py <best.pt> <front.mp4> <back_left.mp4> <back_right.mp4> --out multicam_14_43 --save-crops 10
python multicam_ids.py <best.pt> <front.mp4> <back_left.mp4> <back_right.mp4> --out multicam_14_55 --save-crops 10

# 2. link IDs to the ground truth + build the dataset (14_43 = train/val, 14_55 = test)
python match_logfile.py multicam_14_43 14_43_ground_truth_ai_app.xlsx --out match_14_43.csv --make-dataset datasets/cls --split trainval
python match_logfile.py multicam_14_55 14_55_ground_truth_ai_app.xlsx --out match_14_55.csv --make-dataset datasets/cls --split test

# 3. train + evaluate the classifier
python train_classifier.py datasets/cls --epochs 30 --oversample 5 --name primagaz_cls_v1
python train_classifier.py datasets/cls --weights runs/classify/primagaz_cls_v1/weights/best.pt --max-fpr 0.1

# 4. OCR
python ocr_read.py multicam_14_55 --match match_14_55.csv --per-id 30 --out ocr_14_55.csv
python ocr_read.py multicam_14_43 --match match_14_43.csv --per-id 30 --out ocr_14_43.csv
```
Every script shows its options with `--help`.

---

## Results

### Matching global IDs to the ground truth
| | 14_43 | 14_55 |
|---|---|---|
| Global IDs / Excel bottles | 172 / 172 | 111 / 112 |
| Matched | 170 | 110 |
| Colour agreement | **100%** | **100%** |
| NOK bottles matched | 16 / 16 | 13 / 13 |

The unmatched items are single-camera partial detections and placeholder rows after the video ends.

### Classifier (test set 14_55: 110 bottles, 13 NOK)
| | WS4 | **WS5** |
|---|---|---|
| NOK recall | 4 / 12 (33%) | **10 / 13 (77%)** |
| False alarms (OK pushed out) | 7 / 85 | 11 / 97 |
| Accuracy | 84.5% | 87.3% (always-OK baseline 88.2%) |
| AUROC | – | **0.908** |
| Threshold chosen on | test | validation (0.184) |

### OCR (both sessions, 30 crops per bottle)
| | Read (coverage) | Correct (precision) |
|---|---|---|
| Year | 82 / 199 (41%) | 79 / 82 (96%) |
| Tare | 64 / 215 (30%) | 62 / 64 (97%) |

### Findings
- 26 of the 29 NOK bottles are NOK because of their year (unreadable or before 2025), not visible damage.
- OCR is precise but its coverage is too low to treat "unreadable" as NOK yet, so the classifier makes the
  decision for now. Adding the OCR year check to the classifier caught no extra NOK bottles on the test set.
- Next: higher-resolution crops from the original 2704×1520 videos for OCR, telling the production year from the
  test year, and showing the decision per bottle in the demo video.

---