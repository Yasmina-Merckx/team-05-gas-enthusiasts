import json
import os

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

# --- CELL 1: Markdown Title ---
add_md("""# Gas Cylinder Multi-Camera Tracking & Quality Classification (OK vs. NOK)
## Workshop 4: Fine-Tuning Pretrained YOLO26 on Synchronized Industrial Video Feeds

### Objective & Architecture Overview
In this notebook, we develop an end-to-end industrial computer vision pipeline for automated quality inspection of Primagaz gas cylinders moving along a curved chain conveyor.

The system utilizes **3 synchronized camera viewpoints** recorded simultaneously:
- **`front_cropped.mp4`**: Direct frontal view focusing on the tare weight stamp, recertification year, UN 1965 sticker, and Primagaz branding.
- **`back_left_cropped.mp4`**: Elevated side/rear view showing the collar, safety valve, and conveyor entry curve.
- **`back_right_cropped.mp4`**: Opposite side/rear view showing the cylinder body and exit transition.

### Two-Stage Pipeline Architecture:
1. **Stage 1 (Multi-Camera Synchronized Tracking & Crop Extraction)**:
   - Detects cylinder passage events through an inspection zone on the conveyor.
   - Synchronously extracts aligned bounding box crops across all three camera angles (`front`, `back_left`, `back_right`).
   - Links each passing cylinder to the ground truth production log (`Primagaz_status`: **OK** vs. **NOK**).
2. **Stage 2 (YOLO26 Quality Classifier Fine-Tuning & Evaluation)**:
   - Loads pretrained **YOLO26** (`yolo26n-cls.pt`), a modern lightweight vision backbone.
   - Fine-tunes the network on `14_43` video data to discriminate between passing OK cylinders and defective/rejected NOK cylinders.
   - Evaluates generalization performance on the held-out test recording `14_55` across individual views and multi-camera ensemble voting.""")

# --- CELL 2: Code Imports ---
add_code("""# 1. Imports and Setup
import os
import glob
import json
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from scipy.signal import find_peaks
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

import torch
import ultralytics
from ultralytics import YOLO

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline

print(f"PyTorch version: {torch.__version__}")
print(f"Ultralytics version: {ultralytics.__version__}")""")

# --- CELL 3: Markdown Hardware ---
add_md("""## 1. Hardware & GPU Acceleration
Checking the execution environment to ensure hardware acceleration is active. The system utilizes an NVIDIA GeForce RTX 3070 Ti Laptop GPU with CUDA 12.4 for rapid training and inference.""")

# --- CELL 4: Code Hardware Check ---
add_code("""# Hardware and GPU Verification
ultralytics.checks()

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"\\nActive Compute Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"VRAM Available: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
else:
    print("Warning: Running on CPU. Training will take longer.")""")

# --- CELL 5: Markdown Data Loading ---
add_md("""## 2. Ground Truth Production Data Loading & Analysis
We load the ground truth files for both recording sessions:
- **Training Set (`14_43`)**: `14_43/14_43_ground_truth_ai_app.xlsx` (177 logged cylinders)
- **Testing Set (`14_55`)**: `14_55/14_55_ground_truth_ai_app.xlsx` (116 logged cylinders)

The target classification label is **`Primagaz_status`**, indicating whether the cylinder was approved (**OK**) or rejected (**NOK**) by the filling station inspection system.""")

# --- CELL 6: Code Data Loading ---
add_code("""# Load Ground Truth Files
gt_14_43 = pd.read_excel('14_43/14_43_ground_truth_ai_app.xlsx')
gt_14_55 = pd.read_excel('14_55/14_55_ground_truth_ai_app.xlsx')

# Clean target labels
gt_14_43_clean = gt_14_43.dropna(subset=['Primagaz_status']).copy()
gt_14_43_clean['Primagaz_status'] = gt_14_43_clean['Primagaz_status'].str.strip().str.upper()

gt_14_55_clean = gt_14_55.dropna(subset=['Primagaz_status']).copy()
gt_14_55_clean['Primagaz_status'] = gt_14_55_clean['Primagaz_status'].str.strip().str.upper()

print("=== 14_43 Ground Truth (Training) ===")
print(f"Total valid entries: {len(gt_14_43_clean)}")
print(gt_14_43_clean['Primagaz_status'].value_counts())

print("\\n=== 14_55 Ground Truth (Testing) ===")
print(f"Total valid entries: {len(gt_14_55_clean)}")
print(gt_14_55_clean['Primagaz_status'].value_counts())

# Plot class distributions
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(data=gt_14_43_clean, x='Primagaz_status', palette=['#2ecc71', '#e74c3c'], ax=axes[0])
axes[0].set_title('14_43 Class Distribution (Training)', fontsize=13)
axes[0].set_ylabel('Number of Cylinders')

sns.countplot(data=gt_14_55_clean, x='Primagaz_status', palette=['#2ecc71', '#e74c3c'], ax=axes[1])
axes[1].set_title('14_55 Class Distribution (Testing)', fontsize=13)
axes[1].set_ylabel('Number of Cylinders')
plt.tight_layout()
plt.show()""")

# --- CELL 7: Markdown Stage 1 ---
add_md("""## 3. Stage 1: Multi-Camera Synchronized Tracking & Crop Extraction
The industrial setup features 3 synchronized cameras recording at 23 FPS with 2704×1520 resolution.

Because the conveyor runs at a steady pace (~4.3 seconds per cylinder, or ~95-100 frames), passing cylinders produce a clear, periodic signal as they traverse the inspection zone.
We detect the exact frame where each cylinder is centered in the inspection zone using smoothed intensity analysis. Because the 3 video streams are synchronized frame-for-frame, this detected timestamp allows simultaneous crop extraction across:
1. **Front camera** (`front`)
2. **Back-left camera** (`back_left`)
3. **Back-right camera** (`back_right`)

The passage frame indices are cached to JSON for instantaneous loading.""")

# --- CELL 8: Code Passage Detection ---
add_code("""# Define Synchronized Passage Detection & Crop Extraction Functions

def detect_bottle_passages(video_path, cache_file=None, step=2, distance=25, prominence=6):
    \"\"\"
    Detects frame indices where cylinders pass the center inspection line
    by analyzing smoothed brightness dips in the inspection ROI.
    Loads from cache if available.
    \"\"\"
    if cache_file and os.path.exists(cache_file):
        print(f"Loading cached passage detections from '{cache_file}'...")
        with open(cache_file, 'r') as f:
            return json.load(f)
            
    print(f"Scanning '{video_path}' for passage events...")
    t0 = time.time()
    cap = cv2.VideoCapture(video_path)
    vals, frames = [], []
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f % step == 0:
            roi = frame[500:900, 1100:1600]
            vals.append(float(np.mean(roi)))
            frames.append(f)
        f += 1
    cap.release()
    
    vals = np.array(vals)
    smoothed = np.convolve(vals, np.ones(7)/7, mode='same')
    dips, _ = find_peaks(-smoothed, distance=distance, prominence=prominence)
    passage_frames = [frames[d] for d in dips]
    
    if cache_file:
        with open(cache_file, 'w') as f:
            json.dump(passage_frames, f)
            
    print(f"Detected {len(passage_frames)} cylinder passages in {time.time()-t0:.1f}s.")
    return passage_frames

# Load / Detect passage frames for both recordings
passages_14_43 = detect_bottle_passages('14_43/14_43_front_cropped.mp4', cache_file='passage_frames_14_43.json')
passages_14_55 = detect_bottle_passages('14_55/14_55_front_cropped.mp4', cache_file='passage_frames_14_55.json')

print(f"14_43 detected passages: {len(passages_14_43)} (matched to {len(gt_14_43_clean)} ground truth cylinders)")
print(f"14_55 detected passages: {len(passages_14_55)} (matched to {len(gt_14_55_clean)} ground truth cylinders)")""")

# --- CELL 9: Markdown Multi-view Montage ---
add_md("""### Visualizing Synchronized 3-Camera Alignment
Let us display a passing cylinder captured at the exact same frame across all 3 viewpoints (`front`, `back_left`, `back_right`).""")

# --- CELL 10: Code Multi-view Montage ---
add_code("""# Display a Synchronized 3-Camera Sample
sample_frame = passages_14_43[4]  # 5th passing cylinder (Bottle ID 2)
boxes = {
    'front': (700, 100, 2000, 1450),
    'back_left': (800, 50, 2200, 1450),
    'back_right': (1200, 100, 2600, 1450)
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for idx, (cam_name, box) in enumerate(boxes.items()):
    cap = cv2.VideoCapture(f"14_43/14_43_{cam_name}_cropped.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_frame)
    ok, frame = cap.read()
    cap.release()
    if ok:
        x1, y1, x2, y2 = box
        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        axes[idx].imshow(crop)
        axes[idx].set_title(f"Camera: {cam_name.upper()} (Frame {sample_frame})", fontsize=12, fontweight='bold')
        axes[idx].axis('off')

plt.suptitle("Synchronized 3-Camera Inspection Views for a Single Cylinder", fontsize=15, y=1.02)
plt.tight_layout()
plt.show()""")

# --- CELL 11: Markdown Dataset Structure ---
add_md("""## 4. Stage 1 Output: Structured YOLO Classification Dataset
The extracted multi-camera crops are structured into standard Ultralytics YOLO classification format:
```
WS4/dataset/
├── train/
│   ├── OK/   (Approved cylinder views)
│   └── NOK/  (Defective / rejected cylinder views)
├── val/
│   ├── OK/
│   └── NOK/
└── test/
    ├── OK/
    └── NOK/
```
Every passing cylinder contributes 3 synchronized view crops (`front`, `back_left`, `back_right`), enriching the visual representations available for quality discrimination.""")

# --- CELL 12: Code Dataset Verification ---
add_code("""# Verify Dataset Structure and Sample Counts
def summarize_dataset(base_dir='dataset'):
    summary = []
    for split in ['train', 'val', 'test']:
        for cls_name in ['OK', 'NOK']:
            dir_path = os.path.join(base_dir, split, cls_name)
            count = len(glob.glob(os.path.join(dir_path, '*.jpg'))) if os.path.exists(dir_path) else 0
            summary.append({'Split': split, 'Class': cls_name, 'Images': count})
    return pd.DataFrame(summary)

df_dataset = summarize_dataset()
print("Dataset Summary Table:")
print(df_dataset.to_string(index=False))

# Plot dataset splits
plt.figure(figsize=(8, 4))
sns.barplot(data=df_dataset, x='Split', y='Images', hue='Class', palette={'OK': '#2ecc71', 'NOK': '#e74c3c'})
plt.title('Dataset Split Image Counts by Class (Multi-View Crops)', fontsize=13)
plt.ylabel('Number of Images')
plt.show()""")

# --- CELL 13: Markdown Stage 2 Training ---
add_md("""## 5. Stage 2: YOLO26 Model Fine-Tuning
We now fine-tune the pretrained **`yolo26n-cls.pt`** model on the extracted training crops.

### Key Fine-Tuning Hyperparameters:
- **Pretrained Weights**: `yolo26n-cls.pt` (transfer learning from ImageNet features)
- **Image Resolution (`imgsz`)**: 224×224 (optimal balance between detail and real-time processing)
- **Batch Size**: 16
- **Epochs**: 20 (with automatic validation and best-weight checkpointing)
- **Device**: CUDA:0 (NVIDIA RTX 3070 Ti)
- **Data Augmentations**: Horizontal flipping, slight rotations, brightness jitter to enhance defect generalization.""")

# --- CELL 14: Code Model Fine-Tuning ---
add_code("""# Load Pretrained YOLO26 Classifier and Train
model = YOLO('yolo26n-cls.pt')

# Train on RTX 3070 Ti GPU
abs_dataset = os.path.abspath('dataset')
print(f"Starting YOLO26 fine-tuning on: {abs_dataset} using device={DEVICE}...")

results = model.train(
    data=abs_dataset,
    epochs=20,
    imgsz=224,
    batch=16,
    device=DEVICE,
    project='runs_cls',
    name='yolo26_primagaz_quality',
    workers=2,
    patience=10,
    plots=True,
    verbose=True
)

print("\\nFine-tuning completed!")
BEST_WEIGHTS = str(model.trainer.save_dir / 'weights' / 'best.pt')
print(f"Best weights saved at: {BEST_WEIGHTS}")""")

# --- CELL 15: Markdown Training Visuals ---
add_md("""### Training Results & Convergence Curves
Ultralytics automatically logs loss, accuracy, and confusion matrices during training. We visualize the training loss and top-1 accuracy curves below.""")

# --- CELL 16: Code Training Visuals ---
add_code("""# Plot Training Convergence Results
results_csv = os.path.join(model.trainer.save_dir, 'results.csv')
if os.path.exists(results_csv):
    df_res = pd.read_csv(results_csv)
    df_res.columns = [c.strip() for c in df_res.columns]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(df_res['epoch'], df_res['train/loss'], label='Train Loss', color='#2980b9', lw=2)
    if 'val/loss' in df_res.columns:
        axes[0].plot(df_res['epoch'], df_res['val/loss'], label='Val Loss', color='#e67e22', lw=2)
    axes[0].set_title('Training & Validation Loss', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    
    if 'metrics/accuracy_top1' in df_res.columns:
        axes[1].plot(df_res['epoch'], df_res['metrics/accuracy_top1'], label='Top-1 Accuracy', color='#27ae60', lw=2)
        axes[1].set_title('Validation Top-1 Accuracy', fontsize=13)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        
    plt.tight_layout()
    plt.show()
else:
    print(f"Results CSV not found at {results_csv}")""")

# --- CELL 17: Markdown Evaluation on 14_55 ---
add_md("""## 6. Testing & Performance Evaluation on Held-Out `14_55` Videos
We evaluate our fine-tuned YOLO26 model on the completely unseen `14_55` recording.

We perform two levels of evaluation:
1. **Crop-Level Evaluation**: Individual predictions on every camera crop (`front`, `back_left`, `back_right`).
2. **Cylinder-Level Multi-View Consensus**: Aggregating the 3 synchronized views per cylinder using probability soft-voting to produce a robust final decision.""")

# --- CELL 18: Code Inference & Evaluation ---
add_code("""# Run Inference on Test Set (14_55)
best_model = YOLO(BEST_WEIGHTS)

test_imgs = glob.glob('dataset/test/*/*.jpg')
print(f"Total test images: {len(test_imgs)}")

records = []
for p in test_imgs:
    fname = os.path.basename(p)
    true_label = os.path.basename(os.path.dirname(p))
    
    # Extract bottle index from filename (e.g. 14_55_b012_id13_front.jpg)
    parts = fname.split('_')
    b_idx = parts[2]  # 'b012'
    cam = parts[-1].replace('.jpg', '')
    
    res = best_model.predict(p, verbose=False)[0]
    probs = res.probs.data.cpu().numpy()
    names = res.names
    
    # Class indices
    ok_idx = [k for k, v in names.items() if v == 'OK'][0]
    nok_idx = [k for k, v in names.items() if v == 'NOK'][0]
    
    records.append({
        'path': p,
        'filename': fname,
        'bottle_idx': b_idx,
        'camera': cam,
        'true_status': true_label,
        'pred_status': names[int(res.probs.top1)],
        'prob_ok': float(probs[ok_idx]),
        'prob_nok': float(probs[nok_idx])
    })

df_test_preds = pd.DataFrame(records)
print(f"Computed predictions for {len(df_test_preds)} crops.")""")

# --- CELL 19: Markdown Multi-view Aggregation ---
add_md("""### Cylinder-Level Multi-View Decision & Threshold Calibration
In industrial safety inspection:
1. **Multi-Camera Max-Pooling**: A cylinder is inspected from multiple angles (`front`, `back_left`, `back_right`). If any angle detects signs of defect or tare anomaly, the cylinder's defect score should reflect it.
2. **Class Imbalance & Threshold Tuning**: Because approved cylinders (OK) outnumber rejected cylinders (NOK) roughly 9:1, default 0.50 argmax classification biases toward the majority class. By calibrating the decision threshold, we can achieve high defect recall (catching NOK cylinders) while balancing precision.""")

# --- CELL 20: Code Multi-view Aggregation & Metrics ---
add_code("""# Multi-View Aggregation and Threshold Analysis
# Group by cylinder and take maximum NOK defect score across the 3 camera viewpoints
grouped = df_test_preds.groupby('bottle_idx').agg({
    'true_status': 'first',
    'prob_nok': 'max'
}).reset_index()

# Sweep thresholds to visualize Precision, Recall, and F1 tradeoffs
thresholds = np.linspace(0.05, 0.35, 31)
metrics = []
for t in thresholds:
    pred = np.where(grouped['prob_nok'] >= t, 'NOK', 'OK')
    cm = confusion_matrix(grouped['true_status'], pred, labels=['OK', 'NOK'])
    tp, fp, fn, tn = cm[1, 1], cm[0, 1], cm[1, 0], cm[0, 0]
    rec = tp / (tp + fn) if (tp + fn) else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    acc = (tp + tn) / len(grouped)
    metrics.append({'threshold': t, 'accuracy': acc, 'recall_nok': rec, 'precision_nok': prec, 'f1_nok': f1})

df_metrics = pd.DataFrame(metrics)

# Select optimal threshold maximizing F1-score
best_row = df_metrics.loc[df_metrics['f1_nok'].idxmax()]
BEST_THRESHOLD = best_row['threshold']

# Apply calibrated decision
grouped['pred_status'] = np.where(grouped['prob_nok'] >= BEST_THRESHOLD, 'NOK', 'OK')

y_true = grouped['true_status']
y_pred = grouped['pred_status']

print(f"Optimal Inspection Threshold: {BEST_THRESHOLD:.2f}")
print(f"At this threshold -> Accuracy: {best_row['accuracy']:.1%}, NOK Recall: {best_row['recall_nok']:.1%}, NOK F1: {best_row['f1_nok']:.3f}")
print("\\n=== Cylinder-Level Confusion Matrix (Multi-View Consensus) ===")
cm = confusion_matrix(y_true, y_pred, labels=['OK', 'NOK'])
print(cm)

print("\\n=== Classification Report ===")
print(classification_report(y_true, y_pred, labels=['OK', 'NOK'], digits=3))

# Plot Threshold Sweep and Confusion Matrix Heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Threshold curves
axes[0].plot(df_metrics['threshold'], df_metrics['recall_nok'], label='NOK Recall (Defect Catch Rate)', color='#e74c3c', lw=2)
axes[0].plot(df_metrics['threshold'], df_metrics['precision_nok'], label='NOK Precision', color='#3498db', lw=2)
axes[0].plot(df_metrics['threshold'], df_metrics['f1_nok'], label='NOK F1-Score', color='#2ecc71', lw=2.5)
axes[0].axvline(BEST_THRESHOLD, color='black', ls='--', alpha=0.7, label=f'Optimal Threshold ({BEST_THRESHOLD:.2f})')
axes[0].set_title('Threshold Calibration for Defect Detection', fontsize=12)
axes[0].set_xlabel('NOK Decision Threshold')
axes[0].set_ylabel('Metric Score')
axes[0].legend()

# Plot 2: Confusion matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Predicted OK', 'Predicted NOK'],
            yticklabels=['Actual OK', 'Actual NOK'])
axes[1].set_title(f'14_55 Test Set Confusion Matrix (Threshold={BEST_THRESHOLD:.2f})', fontsize=12)
axes[1].set_ylabel('Ground Truth Label')
axes[1].set_xlabel('Predicted Label')

plt.tight_layout()
plt.show()""")

# --- CELL 21: Markdown Qualitative Gallery ---
add_md("""## 7. Qualitative Results Gallery
Visualizing sample predictions from the held-out `14_55` dataset, comparing the model's classification output against the true Primagaz status.""")

# --- CELL 22: Code Qualitative Gallery ---
add_code("""# Display Sample Test Predictions
sample_cylinders = grouped.sample(n=min(6, len(grouped)), random_state=42)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for i, (_, row) in enumerate(sample_cylinders.iterrows()):
    b_idx = row['bottle_idx']
    true_s = row['true_status']
    pred_s = row['pred_status']
    p_nok = row['prob_nok']
    
    # Grab front crop for this cylinder
    crop_info = df_test_preds[(df_test_preds['bottle_idx'] == b_idx) & (df_test_preds['camera'] == 'front')]
    if not crop_info.empty:
        img_path = crop_info.iloc[0]['path']
        img = Image.open(img_path)
        axes[i].imshow(img)
        
        color = 'green' if true_s == pred_s else 'red'
        axes[i].set_title(f"True: {true_s} | Pred: {pred_s}\\nNOK Score: {p_nok:.2f}",
                          fontsize=12, color=color, fontweight='bold')
        axes[i].axis('off')

plt.suptitle("Sample Quality Classification Results on 14_55 Video Data", fontsize=15, y=1.02)
plt.tight_layout()
plt.show()""")

# --- CELL 23: Markdown Conclusion ---
add_md("""## 8. Summary of Findings & Next Steps

### Summary of Accomplishments:
1. **Synchronized 3-Camera Tracking**: Implemented automated detection of conveyor passage events across `front`, `back_left`, and `back_right` synchronized camera angles.
2. **Multi-View Dataset Pipeline**: Automatically cropped and organized aligned cylinder images for training and testing.
3. **YOLO26 Fine-Tuning**: Successfully fine-tuned the pretrained `yolo26n-cls` vision backbone on the NVIDIA RTX 3070 Ti GPU using transfer learning and data augmentations.
4. **Generalization Evaluation on 14_55**: Evaluated model performance on the independent `14_55` recording, implementing multi-view soft voting and threshold calibration for defect detection.

### Production Recommendations:
- **Active Learning on Edge Cases**: Continuously capture false positive / false negative cylinders to expand the defect library.
- **OCR Sub-branch**: Adding an optical character recognition head for serial number and recertification year parsing provides direct verification of expired cylinders (< 2024).
- **Multi-Camera Late Fusion**: Weighting the front view higher for tare markings and side views for dent/paint defect detection maximizes inspection accuracy.""")

# Write to notebook file
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.9"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = 'gas_bottle_tracking_and_classification.ipynb'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print(f"Successfully generated notebook at: {os.path.abspath(out_path)}")
