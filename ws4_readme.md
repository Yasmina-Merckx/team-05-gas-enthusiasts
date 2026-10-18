# WS3 – Multi-camera bottle detection and tracking

## Files

| File | What it does | Input | Output |
|---|---|---|---|
| `extract_frames.py` | Takes evenly spread frames from each video for labeling. Skips near-identical frames (conveyor standing still). File names keep the camera and frame number. | camera videos | `frames_to_label/<camera>_f<frame>.jpg` |
| `prepare_dataset.py` | Turns a CVAT export into a YOLO dataset. Splits **by time** per video: first 70% train, next 15% validation, last 15% test, so frames of the same bottle never land in two splits. | unzipped CVAT export(s) | `datasets/primagaz_v2/` with `data.yaml` and `test_starts.json` |
| `cut_test_clips.py` | Cuts the test part (the footage the model never trained on) out of every camera video, all from the same moment. | camera videos + `test_starts.json` | `test_clips/<camera>_test.mp4` |
| `train_detector.py` | Fine-tunes YOLO26n (COCO-pretrained) on the dataset and prints the scores on the validation and test split. | `data.yaml` | `runs/detect/<name>/weights/best.pt` + training plots |
| `multicam_ids.py` | Tracks bottles in every camera, links the views and gives each bottle one global ID. Writes a CSV, a grid demo video and optional crops per bottle. | `best.pt` + one video per camera | `multicam_out/` (see below) |
| `requirements.txt` | Python packages to install. | | |

## How the global ID works (`multicam_ids.py`)

All cameras look at the same spot, so the bottle standing there at a given moment is the same physical
bottle in every view. We match bottles by **time**, not by appearance (they all look alike).

1. **Detect and track per camera:** YOLO finds the bottles, ByteTrack follows them from frame to frame.
   These tracker IDs are local: camera 1 may call a bottle 5 while camera 2 calls it 12.
2. **Spot bottle:** in every frame, the largest box (at least 5% of the frame) is the bottle at the spot.
   Smaller boxes are neighbouring bottles.
3. **Visits:** each camera's timeline is cut into visits (one bottle arrives, stays, leaves).
   Visits shorter than 0.5 s are ignored (false detections); a tracker ID switch on the same bottle is
   merged back.
4. **Sync:** the visit timelines are slid against each other to find the time offset between cameras
   (in case the videos do not start at exactly the same moment).
5. **Global ID:** visits from different cameras that overlap in time are the same bottle. Groups are
   numbered in order of arrival, so IDs go up 1, 2, 3, … If one camera misses a bottle, the others still
   give it its ID.

Outputs in `multicam_out/`:

| File | Content |
|---|---|
| `bottles.csv` | One row per global ID: start/end time and in which cameras it was seen |
| `visits.csv` | One row per camera visit, with the local tracker IDs (for debugging) |
| `multicam.mp4` | Grid video: the three views + info panel. Green box + `ID n` = bottle at the spot, grey = other bottles |
| `crops/ID_007/<camera>_f001234.jpg` | With `--save-crops N`: N crops per bottle per camera, for classification |
| `crops_index.csv` | List of all crops (global ID, camera, frame, path) |

## How to run

```bash
pip install -r requirements.txt

# 1. frames for labeling (then label them in CVAT with one class: gas_bottle)
python extract_frames.py "D:/14_55/*.mp4" --per-video 120 --out frames_to_label

# 2. CVAT export -> dataset with train/val/test split by time
python prepare_dataset.py datasets/cvat_export --out datasets/primagaz_v2

# 3. test clips (the last part of every video, never used for training)
python cut_test_clips.py "D:/14_55" datasets/primagaz_v2/test_starts.json --out test_clips

# 4. train the detector
python train_detector.py datasets/primagaz_v2/data.yaml --name primagaz_det_v2

# 5. global IDs + demo video + crops
python multicam_ids.py runs/detect/primagaz_det_v2/weights/best.pt \
    test_clips/14_55_front_cropped_test.mp4 \
    test_clips/14_55_back_left_cropped_test.mp4 \
    test_clips/14_55_back_right_cropped_test.mp4 \
    --out multicam_out --save-crops 10
```

Every script explains its options with `--help`. Useful `multicam_ids.py` settings:

| Problem in the video | Setting |
|---|---|
| One bottle gets two IDs | increase `--max-gap` (e.g. 1.0) |
| Two bottles get one ID | decrease `--max-gap` (e.g. 0.3) |
| The bottle at the spot often has no green box | decrease `--min-area` (e.g. 0.03) |
| Processing is slow | `--vid-stride 2` (every 2nd frame) |

## Data (not in this repository)

The videos, labeled frames, datasets, crops and trained weights are **Primagaz company data**. They are
kept locally and are not pushed to GitHub (see `.gitignore`).
They come from the course AWS share (`14_55` recordings + logfile).

Labeling was done locally in CVAT (Docker) with one class, `gas_bottle`.
Dataset: 465 images (3 cameras + NOK pictures), about 920 boxes.

## Results so far

Detector YOLO26n, test split (last ~1 min of the 14_55 videos, never seen in training):

| Precision | Recall | mAP50 | mAP50-95 | 
|---|---|---|---|---|
| 0.945 | 0.901 | 0.955 | 0.723 |

The test footage comes from the same recording session as the training data: a fair test, not a hard one.

## Next: classification

`--save-crops` gives every global ID crops from all three angles. Linking global IDs to the rows of the
ground-truth logfile (operator decision OK/NOK) turns these crops into labeled training data.
Planned checks (a bottle is NOK if one fails): Primagaz owner, neck/collar type, damage, recertification
year ≥ 2025 and readable tare weight (OCR).

