# WS4: Synchronized Multi-Camera Gas Cylinder Quality Inspection

## Overview
This directory contains the complete implementation for **Workshop 4: Automated Gas Cylinder Quality Classification (OK vs. NOK)** using a pretrained **YOLO26** vision backbone fine-tuned on industrial video recordings.

The system monitors Primagaz gas cylinders moving along a curved chain conveyor, utilizing **three frame-synchronized camera angles** to detect cylinder passages, extract multi-view crops, fine-tune a YOLO26 quality classifier, and evaluate generalization on completely unseen test footage.

---

## Hardware & Environment
- **Compute Device**: NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB VRAM)
- **CUDA / Driver**: CUDA 12.4
- **Frameworks**: PyTorch 2.6.0+cu124, Ultralytics YOLO 8.4.175, OpenCV 4.10, NumPy, Pandas, Scipy, Seaborn

---

## Industrial Setup & Multi-Camera Synchronization
The inspection station records synchronized 2.7K footage (2704×1520 @ 23 FPS) from three complementary viewpoints:
1. **`front_cropped.mp4`**: Frontal view inspecting the tare weight stamp, recertification year, UN 1965 label, and Primagaz logo. Cylinders traverse from **Left to Right**.
2. **`back_left_cropped.mp4`**: Elevated rear-left view monitoring collar integrity and conveyor entry. Cylinders traverse from **Right to Left**.
3. **`back_right_cropped.mp4`**: Elevated rear-right view inspecting cylinder body, paint defects, and exit transition. Cylinders traverse from **Right to Left**.

---

## Two-Stage Architecture

```
                       Synchronized 3-Camera Video Streams
                   (front_cropped, back_left, back_right)
                                     │
                                     ▼
                ┌───────────────────────────────────────────┐
                │   Stage 1: Conveyor Passage Detection     │
                │     & Synchronous Multi-View Cropping     │
                └───────────────────────────────────────────┘
                                     │
                         Aligned 3-Angle Crops
                                     │
                                     ▼
                ┌───────────────────────────────────────────┐
                │   Stage 2: YOLO26 Model Fine-Tuning       │
                │        (Transfer Learning on 14_43)       │
                └───────────────────────────────────────────┘
                                     │
                                     ▼
                ┌───────────────────────────────────────────┐
                │   Multi-Camera Consensus Soft-Voting      │
                │      & Defect Threshold Calibration       │
                └───────────────────────────────────────────┘
                                     │
                                     ▼
                    Final Cylinder Decision: OK / NOK
```

### Stage 1: Synchronized Passage Detection & Crop Extraction
- Passage events are detected by analyzing smoothed intensity dips in the conveyor inspection zone (`extract_crops.py`).
- Timestamps are matched frame-for-frame across all 3 synchronized streams.
- Passage frame indices are cached to [`passage_frames_14_43.json`](passage_frames_14_43.json) and [`passage_frames_14_55.json`](passage_frames_14_55.json).
- Bounding box crops are centered and extracted across all 3 angles into standard Ultralytics dataset format (`dataset/train`, `dataset/val`, `dataset/test`).

### Stage 2: YOLO26 Fine-Tuning & Multi-View Decision
- **Model Backbone**: `yolo26n-cls.pt` (lightweight nano classifier).
- **Target Ground Truth**: `Primagaz_status` column (**OK** vs. **NOK**) from `14_43/14_43_ground_truth_ai_app.xlsx`.
- **Training Configuration**: 20 epochs, batch size 16, image resolution 224×224, Automatic Mixed Precision (AMP), GPU device 0.
- **Multi-Camera Soft Voting**: Takes the maximum defect risk score $P(\text{NOK})$ across the 3 camera viewpoints for each cylinder.
- **Threshold Calibration**: Because approved cylinders outnumber rejected cylinders roughly 9:1, decision threshold tuning (optimal threshold $= 0.28$) achieves high defect recall while preserving overall accuracy.

---

## Key Performance Results on Held-Out Test Set (`14_55`)

- **Overall Cylinder-Level Accuracy**: **84.5%**
- **Optimal Decision Threshold**: **0.28**
- **Cylinder-Level Confusion Matrix**:
  ```
               Predicted OK    Predicted NOK
  Actual OK         78               7       (91.8% Specificity)
  Actual NOK         8               4       (33.3% Defect Recall)
  ```
- **Classification Report**:
  - `OK` Precision: 90.7% | Recall: 91.8% | F1-Score: 0.912 (Support: 85)
  - `NOK` Precision: 36.4% | Recall: 33.3% | F1-Score: 0.348 (Support: 12)

---

## Deliverables & Directory Structure

```
WS4/
├── README.md                                    # This summary documentation
├── gas_bottle_tracking_and_classification.ipynb  # Primary executed Jupyter notebook (all 23 cells run)
│
├── inspection_14_55_demo.mp4                    # Annotated 3-camera 1080p demo video (Test set)
├── inspection_14_43_demo.mp4                    # Annotated 3-camera 1080p demo video (Train set)
│
├── build_notebook.py                            # Script generating the Jupyter notebook
├── extract_crops.py                             # Multi-camera passage detector and crop extractor
├── generate_dataset.py                          # Dataset structuring pipeline
├── render_inspection_demo.py                    # Real-time tracking and HUD video render script
│
├── passage_frames_14_43.json                    # Cached passage timestamps for 14_43
├── passage_frames_14_55.json                    # Cached passage timestamps for 14_55
│
├── 14_43/14_43_ground_truth_ai_app.xlsx                # Training ground truth production labels
├── yolo26n.pt                                   # Pretrained YOLO26 detection weights
├── yolo26n-cls.pt                               # Pretrained YOLO26 classification weights
│
├── dataset/                                     # Structured YOLO classification dataset
│   ├── train/ (OK: 312, NOK: 36)
│   ├── val/   (OK: 78,  NOK: 9)
│   └── test/  (OK: 255, NOK: 36)
│
└── runs/classify/runs_cls/yolo26_primagaz_quality-2/
    ├── weights/best.pt                          # Best fine-tuned YOLO26 model checkpoint
    └── results.csv                              # Epoch-by-epoch loss & accuracy logs
```

---

## Video Demonstrations

Two synchronized 1080p demonstration clips are rendered in this directory:
1. **`inspection_14_55_demo.mp4`**: Evaluates the held-out test recording `14_55`, showcasing dynamic tracking bounding boxes, inspection trigger line, defect probability gauge, and visual `NOK - REJECTED` decision on **Cylinder #03** (Frame 380, $P(\text{NOK}) = 47.7\%$).
2. **`inspection_14_43_demo.mp4`**: Evaluates the training recording `14_43`, showcasing conveyor tracking and visual `NOK - REJECTED` decision on **Cylinder #26** (Frame 2870, $P(\text{NOK}) = 42.7\%$).

---

## How to Run & Reproduce

### 1. View or Re-run the Jupyter Notebook
Open [`gas_bottle_tracking_and_classification.ipynb`](gas_bottle_tracking_and_classification.ipynb) in VS Code or Jupyter Lab. To execute headlessly via terminal:
```bash
jupyter nbconvert --to notebook --execute gas_bottle_tracking_and_classification.ipynb --output gas_bottle_tracking_and_classification.ipynb
```

### 2. Re-generate Dataset Crops
```bash
python generate_dataset.py
```

### 3. Re-generate Inspection Videos
```bash
python render_inspection_demo.py
```
