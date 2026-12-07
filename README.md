# Primagaz gas-bottle inspection (UCLL AI Applications, Team 05)

- Repository: https://github.com/Yasmina-Merckx/team-05-gas-enthusiasts
- Team: Daniel Pereira, Yasmina Merckx, Murad Yusibli

## 1. What it does

On the Primagaz filling line every gas bottle stops at one inspection spot, filmed by 4 cameras
(`front`, `back_left`, `back_right`, `top`). For every bottle the system decides:

- **FILL**, with the tare weight it read from the bottle, or
- **PUSH** (take it off the line, do not fill).

The decision uses **only the videos**. The ground-truth Excel of a recording is used only to evaluate the
result (and to build training data), never to make the decision.

## 2. Setup

Windows 11 + PowerShell, Python **3.11**. A CUDA GPU is optional but makes a full recording much faster
(we used an RTX 2070, 8 GB). Run all scripts from the repository root; every script has `--help`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch first (GPU, CUDA 12.6; leave out --index-url for CPU only):
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python test_ocr_parse.py        # quick check: all cases pass
```

EasyOCR downloads its models into `easyocr_models/` on first use.

## 3. Data and weights (not in this repository)

The videos, ground-truth Excel files, crops, datasets, trained weights and result CSVs are **Primagaz company
data** and are kept out of git (`.gitignore`). Never commit them. To run the pipeline you need:

**Videos**, one folder per recording (`--videos-dir`), named `<session>_<camera>_cropped.mp4`:

```
D:\13_32\13_32_test_front_cropped.mp4
D:\13_32\13_32_test_back_left_cropped.mp4
D:\13_32\13_32_test_back_right_cropped.mp4
D:\13_32\13_32_test_top_cropped.mp4
D:\13_32\13_32_test_ground_truth_ai_applications.xlsx     (only for evaluation)
```

Other names can be given with `--front`, `--back-left`, `--back-right`, `--top`.

**Trained weights**, at the default paths of `run_pipeline.py` (change with `--detector`, `--print-model`,
`--cls-weights`):

| Model | Path |
|---|---|
| Bottle detector (YOLO26n) | `runs\detect\primagaz_det_v2\weights\best.pt` |
| Print/sticker detector (YOLO26n-OBB) | `runs\obb\print_det\weights\best.pt` |
| OK/NOK classifier (YOLO26n-cls) | `runs\classify\primagaz_cls_v1\weights\best.pt` |

Ground-truth Excel columns used: `Primagaz_status` (operator OK/NOK), `color`, `year` (re-certification
year), `tarra` (tare read by the lecturer), `Pr_Tare_KG` (tare from the filling log).

## 4. Pipeline

`run_pipeline.py` chains the steps below. A step whose output already exists is skipped (`--force` redoes
everything, `--dry-run` only prints the commands). `<s>` = session + `--tag`.

| # | Script | Input | Output | Uses ground truth |
|---|---|---|---|---|
| 1 | `multicam_ids.py` | detector + 3 side videos | `multicam_<s>_c25/` with `bottles.csv`, `visits.csv`, `crops/ID_###/`, `crops_index.csv`: one global ID per bottle, 25 crops per camera | no |
| 2 | `match_logfile.py` | step 1 + Excel | `match_<s>.csv`: global ID ↔ Excel row (bottle colour sequence aligned with Needleman-Wunsch) | **yes** (only with `--excel`) |
| 3 | `add_top_camera.py` | step 1 + front + top video | 25 top crops per bottle added to `crops_index.csv`, `top_check_<s>.jpg` | no (skip with `--no-top`) |
| 4 | `ocr_read.py` | crops + print detector | `ocr_<s>.csv` (tare + year per bottle), `ocr_crops_<s>.csv` (per crop) | no (`--match` only adds a comparison) |
| 5 | `decide.py` | crops + classifier + step 4 | `decisions_<s>.csv`: PUSH/FILL, tare, reason per bottle | no |
| 6 | `benchmark_metrics.py` | steps 2, 4, 5 + Excel | the 3 metrics (printed) + `decisions_<s>_eval.csv` | **yes** (only with `--excel`) |
| 7 | `render_demo.py` | videos + steps 1, 5 | `demo_<s>.mp4` | no (shows the operator's decision too when `--excel` is given) |

How the main steps work:

- **Global IDs (1).** YOLO26n + ByteTrack per camera; the largest box is the bottle at the spot; each camera's
  timeline is cut into stops ("visits"). The cameras are synchronised (see section 7), and visits that overlap
  in synchronised time get one global ID.
- **Top camera (3).** Synchronised by comparing the motion (mean frame difference) of the top and front videos.
- **OCR (4).** The OBB print detector finds the inkjet line ("10.8 KG 2039") and stickers; each print line is
  straightened and read with EasyOCR, the whole crop is read as well (`--combine`), numbers inside a sticker are
  ignored (net weight, not tare). A regex extracts year (2000-2045) and tare (9.0-20.0 kg); the values are voted
  over all crops of a bottle (`--tare-rule majority` in the pipeline: a value needs ≥ 2 crops and > 50% of the
  votes, otherwise "unreadable").
- **Classifier (5).** YOLO26n-cls; bottle score = mean P(NOK) over its side-camera crops (top excluded).

**Decision rule** (`decide.py`):

```
PUSH  if classifier P(NOK) >= 0.184          (threshold chosen on validation data)
      or OCR read a year and it is < 2025
      or OCR could not read the tare          (the filler needs it)
FILL  otherwise, with the OCR tare
```

An unreadable year alone does **not** push (`decide.py --strict-year` changes that).

## 5. Reproduce our results

**Final test run** (13_32 test video, with evaluation):

```powershell
python run_pipeline.py --session 13_32_test --videos-dir D:\13_32 --excel D:\13_32\13_32_test_ground_truth_ai_applications.xlsx --sync hybrid --tag _hybrid
```

**Real use** (no ground truth, decision only): the same command without `--excel`.

**Demo video**: add `--demo-start 60 --demo-duration 60` (seconds in front-camera time).

**Training the models** (needs the labelled datasets, see the script docstrings):

```powershell
# bottle detector: frames for labelling (CVAT, one class gas_bottle) -> dataset split by time -> train
python gasbottles\extract_frames.py "D:/14_55/*.mp4" --per-video 120 --out frames_to_label
python prepare_dataset.py datasets\cvat_export --out datasets\primagaz_v2
python cut_test_clips.py D:\14_55 datasets\primagaz_v2\test_starts.json --out test_clips
yolo detect train model=yolo26n.pt data=datasets\primagaz_v2\data.yaml epochs=60 patience=15 batch=16 imgsz=640 workers=2 device=0 name=primagaz_det_v2

# OK/NOK classifier: global IDs + Excel -> dataset (14_43 = train/val, 14_55 = test) -> train
python match_logfile.py multicam_14_43_c25 14_43_ground_truth_ai_app.xlsx --out match_14_43.csv --make-dataset datasets\cls --split trainval
python match_logfile.py multicam_14_55_c25 14_55_ground_truth_ai_app.xlsx --out match_14_55.csv --make-dataset datasets\cls --split test
python train_classifier.py datasets\cls --epochs 30 --oversample 5 --name primagaz_cls_v1

# print/sticker detector: crops to label in CVAT (rotated boxes "print", "sticker") -> train
python sample_for_labeling.py multicam_14_43_c25 multicam_14_55_c25 --n 240 --out label_print
python train_print.py datasets\cvat_print_export --out datasets\print --epochs 80 --name print_det
```

The `yolo detect train` line is the exact equivalent of `runs\detect\primagaz_det_v2\args.yaml` (the original
training script is not in the repository). `train_classifier.py` and `train_print.py` reproduce their
`args.yaml` as shown.

**Tests**: `python test_ocr_parse.py` (real OCR lines for the regex parsing; add a case for every new rule).

## 6. Results

13_32 test video, 120 bottles in the Excel. No model was trained or tuned on 13_32.

| Camera sync | Dangerous fills (> 0.5 kg too much) | Push F3 (push-all: 0.502) | RMSE tare, filled bottles |
|---|---|---|---|
| original stop-based (first run) | 1 | 0.500 | 1040 g |
| final, motion + stops (`--sync hybrid`) | 1 | 0.427 | 270 g |

The 270 g RMSE comes almost entirely from one misread bottle (17.3 kg read, 15.3 kg real). F3 fell because
one NOK bottle had been pushed in the first run only because its tare was unreadable.

Metrics (`benchmark_metrics.py`): **dangerous fills** = FILLED while the AI tare is > 0.5 kg above the real
tare; **push F3** = F-beta (beta 3) with positive = bottles the operator pushed; **RMSE** in grams over the
filled bottles.

## 7. Main change since the previous report: camera sync

The original sync slides the stop timelines of the cameras over each other. At a steady line rhythm that can
lock one bottle off, so every bottle gets the crops of its neighbour (found on 13_32, confirmed on 14_32 with
`sync_frames.py`). Now (`--sync hybrid`, implemented in `sync_offsets.py`):

1. the offset is measured from the motion of the whole scene (no bottle-period ambiguity);
2. it is refined with the stops, but only within ±1 s (`--refine`), so it can never jump a whole bottle;
3. a warning is printed when the stop-only offset differs by more than 1 s, or the motion correlation is weak.

Tools: `check_sync.py` (compares the offsets of an existing run with the motion method) and `sync_frames.py`
(puts front and other-camera frames side by side for candidate offsets, to check by eye).

## 8. Known issues / weak spots

- The classifier misses damage-type NOKs. (issue #?)
- The tare is unreadable on ~40% of bottles, which pushes many good bottles. (issue #?)
- An operator standing near the front camera is detected as a bottle (fake stops). (issue #?)
- The stop refinement can pull toward a wrong offset (13_32 `back_left` ended at the ±1 s window edge). (issue #?)
- `run_pipeline.py` still defaults to `--sync stops`; pass `--sync hybrid`. (issue #?)

## 9. Repository layout

| File | Purpose |
|---|---|
| `run_pipeline.py` | runs the whole pipeline on one recording |
| `multicam_ids.py` | detection + tracking per camera, camera sync, global IDs, crops |
| `sync_offsets.py` | motion + stop camera sync (`--sync motion/hybrid`) |
| `add_top_camera.py` | syncs the top camera and adds its crops |
| `match_logfile.py` | links global IDs to Excel rows; builds the classifier dataset |
| `ocr_read.py` | tare + year OCR per bottle |
| `decide.py` | PUSH/FILL per bottle, no ground truth |
| `benchmark_metrics.py` | the 3 benchmark metrics against the Excel |
| `render_demo.py` | demo video with boxes, IDs and decisions |
| `check_sync.py` | checks a run's camera offsets with the motion method |
| `sync_frames.py` | visual check of candidate camera offsets |
| `test_ocr_parse.py` | regex tests for the OCR parsing |
| `train_classifier.py` | trains + evaluates the OK/NOK classifier per bottle |
| `train_print.py` | CVAT print/sticker export -> dataset -> OBB detector |
| `sample_for_labeling.py` | picks crops for labelling the print/sticker |
| `prepare_dataset.py` | CVAT export -> YOLO detection dataset, split by time |
| `cut_test_clips.py` | cuts the test part out of every camera video |
| `gasbottles/extract_frames.py` | evenly spread, non-duplicate frames for labelling |
| `gasbottles/WS2_gas_bottle_detection.ipynb` | WS2 notebook (first detector experiments) |
| `daniel/WS4/` | earlier alternative approach (WS4), see [`daniel/WS4/README.md`](daniel/WS4/README.md) |
| `requirements.txt` | pinned Python packages |
