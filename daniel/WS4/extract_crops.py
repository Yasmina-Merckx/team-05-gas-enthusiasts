import os
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

def detect_bottle_passages(video_path, step=2, distance=25, prominence=6):
    """
    Detects frame indices where cylinders pass the inspection line
    using smoothed brightness dips in the inspection ROI.
    """
    cap = cv2.VideoCapture(video_path)
    vals, frames = [], []
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f % step == 0:
            # Inspection ROI in front view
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
    return passage_frames

def extract_crops_for_recording(rec_dir, prefix, gt_df, output_base, is_test=False):
    """
    Extracts synchronized crops for all 3 camera angles for each passage event.
    """
    front_vid = os.path.join(rec_dir, f"{prefix}_front_cropped.mp4")
    bl_vid = os.path.join(rec_dir, f"{prefix}_back_left_cropped.mp4")
    br_vid = os.path.join(rec_dir, f"{prefix}_back_right_cropped.mp4")

    print(f"Detecting passages in {front_vid}...")
    passage_frames = detect_bottle_passages(front_vid, step=2)
    print(f"Found {len(passage_frames)} passages in {prefix}")

    # Ground truth status
    gt_clean = gt_df.dropna(subset=['Primagaz_status']).copy()
    gt_statuses = gt_clean['Primagaz_status'].str.strip().str.upper().tolist()
    gt_ids = gt_clean['id'].tolist() if 'id' in gt_clean.columns else list(range(len(gt_statuses)))

    print(f"Ground truth has {len(gt_statuses)} valid labeled entries")
    num_to_match = min(len(passage_frames), len(gt_statuses))

    cap_front = cv2.VideoCapture(front_vid)
    cap_bl = cv2.VideoCapture(bl_vid)
    cap_br = cv2.VideoCapture(br_vid)

    crop_records = []
    
    # Crop bounding box definitions for 2704x1520 frame
    boxes = {
        'front': (700, 100, 2000, 1450),
        'back_left': (800, 50, 2200, 1450),
        'back_right': (1200, 100, 2600, 1450)
    }

    for idx in range(num_to_match):
        f = passage_frames[idx]
        status = gt_statuses[idx]
        bottle_id = gt_ids[idx]
        
        split = "test" if is_test else ("val" if idx % 5 == 0 else "train")
        target_dir = os.path.join(output_base, split, status)
        os.makedirs(target_dir, exist_ok=True)

        for cam_name, cap, (x1, y1, x2, y2) in [
            ('front', cap_front, boxes['front']),
            ('back_left', cap_bl, boxes['back_left']),
            ('back_right', cap_br, boxes['back_right'])
        ]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            if ok:
                crop = frame[y1:y2, x1:x2]
                crop_resized = cv2.resize(crop, (384, 384))
                fname = f"{prefix}_b{idx:03d}_id{bottle_id}_{cam_name}.jpg"
                save_path = os.path.join(target_dir, fname)
                cv2.imwrite(save_path, crop_resized)
                crop_records.append({
                    'recording': prefix,
                    'bottle_idx': idx,
                    'bottle_id': bottle_id,
                    'frame': f,
                    'camera': cam_name,
                    'status': status,
                    'split': split,
                    'image_path': save_path
                })

    cap_front.release()
    cap_bl.release()
    cap_br.release()
    print(f"Extracted {len(crop_records)} crops for {prefix}")
    return pd.DataFrame(crop_records)

if __name__ == '__main__':
    # 14_43 Training Set
    df_14_43 = pd.read_excel('14_43/14_43_ground_truth_ai_app.xlsx')
    df_crops_train = extract_crops_for_recording('14_43', '14_43', df_14_43, 'dataset', is_test=False)

    # 14_55 Test Set
    df_14_55 = pd.read_excel('14_55/14_55_ground_truth_ai_app.xlsx')
    df_crops_test = extract_crops_for_recording('14_55', '14_55', df_14_55, 'dataset', is_test=True)

    print("All crops successfully generated and organized!")
