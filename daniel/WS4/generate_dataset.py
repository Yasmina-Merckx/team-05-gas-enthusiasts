import os
import json
import time
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

def get_passage_frames(video_path, cache_file, distance=25, prominence=6):
    if os.path.exists(cache_file):
        print(f"Loading cached passage frames from {cache_file}...", flush=True)
        with open(cache_file, 'r') as f:
            return json.load(f)

    print(f"Detecting passages in {video_path}...", flush=True)
    t0 = time.time()
    cap = cv2.VideoCapture(video_path)
    vals = []
    frames = []
    f = 0
    step = 2  # sample every 2nd frame for 2x faster detection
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
    kernel_size = 7
    smoothed = np.convolve(vals, np.ones(kernel_size)/kernel_size, mode='same')
    dips, _ = find_peaks(-smoothed, distance=distance, prominence=prominence)
    passage_frames = [frames[d] for d in dips]
    
    with open(cache_file, 'w') as f:
        json.dump(passage_frames, f)
        
    print(f"Found {len(passage_frames)} passages in {time.time()-t0:.1f}s. Saved to {cache_file}.", flush=True)
    return passage_frames

def extract_camera_crops(video_path, frames, box, cam_name, prefix, gt_statuses, gt_ids, output_base, is_test):
    """
    Extracts crops from a single camera by seeking forward sequentially.
    """
    print(f"Extracting {len(frames)} crops for camera '{cam_name}' from {video_path}...", flush=True)
    t0 = time.time()
    cap = cv2.VideoCapture(video_path)
    x1, y1, x2, y2 = box

    for idx, f in enumerate(frames):
        if idx >= len(gt_statuses):
            break
        status = gt_statuses[idx]
        bottle_id = gt_ids[idx]
        split = "test" if is_test else ("val" if idx % 5 == 0 else "train")
        target_dir = os.path.join(output_base, split, status)
        os.makedirs(target_dir, exist_ok=True)

        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if ok:
            crop = frame[y1:y2, x1:x2]
            crop_resized = cv2.resize(crop, (384, 384))
            fname = f"{prefix}_b{idx:03d}_id{bottle_id}_{cam_name}.jpg"
            cv2.imwrite(os.path.join(target_dir, fname), crop_resized)

    cap.release()
    print(f"Completed '{cam_name}' in {time.time()-t0:.1f}s.", flush=True)

def process_recording(rec_dir, prefix, gt_df, output_base, is_test=False):
    front_vid = os.path.join(rec_dir, f"{prefix}_front_cropped.mp4")
    bl_vid = os.path.join(rec_dir, f"{prefix}_back_left_cropped.mp4")
    br_vid = os.path.join(rec_dir, f"{prefix}_back_right_cropped.mp4")
    cache_file = f"passage_frames_{prefix}.json"

    passage_frames = get_passage_frames(front_vid, cache_file)

    gt_clean = gt_df.dropna(subset=['Primagaz_status']).copy()
    gt_statuses = gt_clean['Primagaz_status'].str.strip().str.upper().tolist()
    gt_ids = gt_clean['id'].tolist() if 'id' in gt_clean.columns else list(range(len(gt_statuses)))

    num_matched = min(len(passage_frames), len(gt_statuses))
    matched_frames = passage_frames[:num_matched]

    # Camera boxes
    boxes = {
        'front': (700, 100, 2000, 1450),
        'back_left': (800, 50, 2200, 1450),
        'back_right': (1200, 100, 2600, 1450)
    }

    # Extract camera by camera
    extract_camera_crops(front_vid, matched_frames, boxes['front'], 'front', prefix, gt_statuses, gt_ids, output_base, is_test)
    extract_camera_crops(bl_vid, matched_frames, boxes['back_left'], 'back_left', prefix, gt_statuses, gt_ids, output_base, is_test)
    extract_camera_crops(br_vid, matched_frames, boxes['back_right'], 'back_right', prefix, gt_statuses, gt_ids, output_base, is_test)

if __name__ == '__main__':
    print("--- Processing 14_43 (Train / Val) ---", flush=True)
    df_14_43 = pd.read_excel('14_43/14_43_ground_truth_ai_app.xlsx')
    process_recording('14_43', '14_43', df_14_43, 'dataset', is_test=False)

    print("--- Processing 14_55 (Test) ---", flush=True)
    df_14_55 = pd.read_excel('14_55/14_55_ground_truth_ai_app.xlsx')
    process_recording('14_55', '14_55', df_14_55, 'dataset', is_test=True)

    print("All crops extracted and organized into dataset/", flush=True)
