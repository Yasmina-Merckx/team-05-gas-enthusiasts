import os
import json
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

def build_demo_video(prefix, video_dir, passage_json, gt_file, start_frame, num_frames, output_name):
    print(f"\n==========================================")
    print(f"Generating Multi-Camera Demo for: {prefix}")
    print(f"Frames {start_frame} to {start_frame + num_frames} ({num_frames/23:.1f}s)")
    print(f"==========================================")

    # 1. Load Ground Truth
    if gt_file.endswith('.xlsx'):
        gt = pd.read_excel(gt_file)
    else:
        gt = pd.read_csv(gt_file)
    gt_clean = gt.dropna(subset=['Primagaz_status']).copy()
    gt_clean['Primagaz_status'] = gt_clean['Primagaz_status'].str.strip().str.upper()
    gt_statuses = gt_clean['Primagaz_status'].tolist()
    gt_ids = gt_clean['id'].tolist() if 'id' in gt_clean.columns else list(range(len(gt_statuses)))

    # 2. Load Passages
    with open(passage_json, 'r') as f:
        passages = json.load(f)

    # 3. Load Trained YOLO Classifier
    model_weights = os.path.join('runs', 'classify', 'runs_cls', 'yolo26_primagaz_quality-2', 'weights', 'best.pt')
    classifier = YOLO(model_weights)

    # 4. Open 3 synchronized video captures
    cap_front = cv2.VideoCapture(os.path.join(video_dir, f"{prefix}_front_cropped.mp4"))
    cap_bl = cv2.VideoCapture(os.path.join(video_dir, f"{prefix}_back_left_cropped.mp4"))
    cap_br = cv2.VideoCapture(os.path.join(video_dir, f"{prefix}_back_right_cropped.mp4"))

    cap_front.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cap_bl.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cap_br.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Pre-classify each passage cylinder in advance
    cylinder_info = {}
    boxes = {
        'front': (700, 100, 2000, 1450),
        'back_left': (800, 50, 2200, 1450),
        'back_right': (1200, 100, 2600, 1450)
    }

    print("Pre-evaluating passage cylinders with YOLO26 multi-camera classifier...")
    for idx, p_frame in enumerate(passages):
        if idx >= len(gt_statuses):
            break
        true_s = gt_statuses[idx]
        b_id = gt_ids[idx]
        
        # Grab crops at p_frame
        p_nok_max = 0.0
        for cam_name, cap, (x1, y1, x2, y2) in [
            ('front', cap_front, boxes['front']),
            ('back_left', cap_bl, boxes['back_left']),
            ('back_right', cap_br, boxes['back_right'])
        ]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, p_frame)
            ok, frame = cap.read()
            if ok:
                crop = frame[y1:y2, x1:x2]
                res = classifier.predict(crop, imgsz=224, verbose=False)[0]
                probs = res.probs.data.cpu().numpy()
                names = res.names
                nok_i = [k for k, v in names.items() if v == 'NOK'][0]
                p_nok_max = max(p_nok_max, float(probs[nok_i]))
        
        # Threshold at 0.28
        pred_decision = 'NOK' if p_nok_max >= 0.28 else 'OK'
        cylinder_info[idx] = {
            'passage_frame': p_frame,
            'true_status': true_s,
            'pred_status': pred_decision,
            'prob_nok': p_nok_max,
            'bottle_id': b_id
        }
        print(f"  Cylinder #{idx:02d} (ID {b_id}) @ frame {p_frame}: True={true_s} | Pred={pred_decision} (P_NOK={p_nok_max:.3f})")

    # Reset video positions
    cap_front.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cap_bl.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cap_br.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # 5. Setup Video Writer (1920 x 1080 @ 23 fps)
    out_w, out_h = 1920, 1080
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_name, fourcc, 23.0, (out_w, out_h))

    # Counters
    inspected_count = 0
    ok_count = 0
    nok_count = 0
    inspected_cylinders = set()

    print(f"\nRendering {num_frames} frames to {output_name}...")
    for f_idx in range(num_frames):
        current_frame = start_frame + f_idx

        ret1, frame_f = cap_front.read()
        ret2, frame_bl = cap_bl.read()
        ret3, frame_br = cap_br.read()

        if not (ret1 and ret2 and ret3):
            print(f"End of stream reached at frame {current_frame}")
            break

        # Find closest passage cylinder
        active_cyl = None
        min_dist = 99999
        for c_idx, c_data in cylinder_info.items():
            dist = abs(current_frame - c_data['passage_frame'])
            if dist < min_dist:
                min_dist = dist
                active_cyl = (c_idx, c_data)

        # Update tally if passage reached
        if active_cyl:
            c_idx, c_data = active_cyl
            if current_frame >= c_data['passage_frame'] and c_idx not in inspected_cylinders:
                inspected_cylinders.add(c_idx)
                inspected_count += 1
                if c_data['pred_status'] == 'OK':
                    ok_count += 1
                else:
                    nok_count += 1

        # Determine motion and state for active cylinder
        is_in_window = min_dist <= 45
        if is_in_window and active_cyl:
            c_idx, c_data = active_cyl
            delta_f = current_frame - c_data['passage_frame']
            
            # Status state: Approaching vs Decided
            if delta_f < -8:
                display_status = "INSPECTING..."
                box_color = (0, 220, 255) # Yellow/Cyan
            else:
                display_status = c_data['pred_status']
                box_color = (40, 220, 50) if display_status == 'OK' else (30, 40, 240) # Bright Green vs Red
            
            p_nok = c_data['prob_nok']
            bottle_id = c_data['bottle_id']

            # Dynamic tracking box centers
            # Front moves Left -> Right: v ~ +16 px/frame
            cx_front = int(1350 + delta_f * 16.0)
            # Back-left & right move Right -> Left: v ~ -16 px/frame
            cx_bl = int(1500 - delta_f * 16.0)
            cx_br = int(1900 - delta_f * 16.0)
        else:
            display_status = "IDLE"
            box_color = (120, 120, 120)
            p_nok = 0.0
            bottle_id = "--"
            cx_front, cx_bl, cx_br = 1350, 1500, 1900

        # --- Draw on Front camera ---
        # Draw trigger line at x=1350
        cv2.line(frame_f, (1350, 50), (1350, 1470), (0, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame_f, "INSPECTION LINE", (1360, 120), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        
        if is_in_window:
            bx1, by1 = max(0, cx_front - 650), 100
            bx2, by2 = min(2704, cx_front + 650), 1450
            cv2.rectangle(frame_f, (bx1, by1), (bx2, by2), box_color, 6)
            
            # Badge
            label_text = f"CYL #{c_idx:02d} (ID {bottle_id}) | {display_status}"
            if display_status in ['OK', 'NOK']:
                label_text += f" (P_NOK: {p_nok:.1%})"
            (lw, lh), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)
            cv2.rectangle(frame_f, (bx1, by1 - 50), (bx1 + lw + 20, by1), box_color, -1)
            cv2.putText(frame_f, label_text, (bx1 + 10, by1 - 12), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

        # --- Draw on Back-Left camera ---
        if is_in_window:
            bx1, by1 = max(0, cx_bl - 700), 50
            bx2, by2 = min(2704, cx_bl + 700), 1450
            cv2.rectangle(frame_bl, (bx1, by1), (bx2, by2), box_color, 6)
            cv2.putText(frame_bl, f"TRACKING CYL #{c_idx:02d}", (bx1 + 15, by1 + 60), cv2.FONT_HERSHEY_DUPLEX, 1.3, box_color, 3, cv2.LINE_AA)

        # --- Draw on Back-Right camera ---
        if is_in_window:
            bx1, by1 = max(0, cx_br - 700), 100
            bx2, by2 = min(2704, cx_br + 700), 1450
            cv2.rectangle(frame_br, (bx1, by1), (bx2, by2), box_color, 6)
            cv2.putText(frame_br, f"TRACKING CYL #{c_idx:02d}", (bx1 + 15, by1 + 60), cv2.FONT_HERSHEY_DUPLEX, 1.3, box_color, 3, cv2.LINE_AA)

        # Assemble Full Canvas (1920 x 1080)
        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas[:] = (20, 24, 30) # Dark modern slate background

        # Header (height: 75)
        cv2.rectangle(canvas, (0, 0), (1920, 75), (14, 17, 22), -1)
        cv2.putText(canvas, "PRIMAGAZ AUTOMATED MULTI-CAMERA QUALITY INSPECTION", (30, 42),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"DATASET: {prefix.upper()} | YOLO26 MULTI-VIEW CLASSIFICATION & TRACKING", (30, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 180, 200), 1, cv2.LINE_AA)

        time_str = f"TIME: {current_frame/23:.1f}s | FRAME: {current_frame}"
        cv2.putText(canvas, time_str, (1500, 48), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)

        # Video Panels
        # Left Panel: Front Camera (w: 1040, h: 740)
        # Resize front video: 2704x1520 -> 1040x585
        resized_front = cv2.resize(frame_f, (1040, 585))
        # Place in (x=25, y=140)
        canvas[140:140+585, 25:25+1040] = resized_front
        cv2.rectangle(canvas, (25, 140), (25+1040, 140+585), (60, 70, 85), 2)
        
        # Front Panel Label Tag
        cv2.rectangle(canvas, (25, 95), (420, 135), (35, 42, 54), -1)
        cv2.putText(canvas, "CAM 1: FRONT (INSPECTION ZONE)", (35, 123), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 255), 1, cv2.LINE_AA)

        # Right Top Panel: Back-Left Camera (w: 780, h: 280)
        resized_bl = cv2.resize(frame_bl, (780, 280))
        canvas[140:140+280, 1090:1090+780] = resized_bl
        cv2.rectangle(canvas, (1090, 140), (1090+780, 140+280), (60, 70, 85), 2)
        cv2.rectangle(canvas, (1090, 95), (1480, 135), (35, 42, 54), -1)
        cv2.putText(canvas, "CAM 2: REAR-LEFT (COLLAR / ENTRY)", (1100, 123), cv2.FONT_HERSHEY_DUPLEX, 0.65, (180, 200, 220), 1, cv2.LINE_AA)

        # Right Bottom Panel: Back-Right Camera (w: 780, h: 280)
        resized_br = cv2.resize(frame_br, (780, 280))
        canvas[445:445+280, 1090:1090+780] = resized_br
        cv2.rectangle(canvas, (1090, 445), (1090+780, 445+280), (60, 70, 85), 2)
        cv2.rectangle(canvas, (1090, 430), (1480, 445), (35, 42, 54), -1)
        cv2.putText(canvas, "CAM 3: REAR-RIGHT (VALVE / EXIT)", (1100, 440), cv2.FONT_HERSHEY_DUPLEX, 0.65, (180, 200, 220), 1, cv2.LINE_AA)

        # --- Footer HUD Dashboard (y: 750 to 1060) ---
        cv2.rectangle(canvas, (25, 755), (1895, 1055), (14, 18, 24), -1)
        cv2.rectangle(canvas, (25, 755), (1895, 1055), (50, 60, 75), 2)

        # Section 1: Live Decision Badge
        cv2.putText(canvas, "LIVE QUALITY DECISION", (45, 790), cv2.FONT_HERSHEY_DUPLEX, 0.7, (180, 195, 210), 1, cv2.LINE_AA)
        badge_box = (45, 810, 480, 930) # x1, y1, x2, y2
        if display_status == 'OK':
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (20, 140, 40), -1)
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (40, 255, 60), 3)
            cv2.putText(canvas, "OK - APPROVED", (badge_box[0]+25, badge_box[1]+75), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
        elif display_status == 'NOK':
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (20, 25, 160), -1)
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (30, 40, 255), 3)
            cv2.putText(canvas, "NOK - REJECTED", (badge_box[0]+15, badge_box[1]+75), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
        elif display_status == 'INSPECTING...':
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (30, 90, 110), -1)
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (0, 220, 255), 2)
            cv2.putText(canvas, "INSPECTING...", (badge_box[0]+45, badge_box[1]+75), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (25, 30, 38), -1)
            cv2.rectangle(canvas, (badge_box[0], badge_box[1]), (badge_box[2], badge_box[3]), (80, 90, 105), 1)
            cv2.putText(canvas, "WAITING PASSAGE", (badge_box[0]+25, badge_box[1]+75), cv2.FONT_HERSHEY_DUPLEX, 1.2, (150, 160, 175), 2, cv2.LINE_AA)

        # Section 2: Defect Risk Gauge Bar
        cv2.putText(canvas, "MULTI-CAMERA DEFECT PROBABILITY GAUGE", (560, 790), cv2.FONT_HERSHEY_DUPLEX, 0.7, (180, 195, 210), 1, cv2.LINE_AA)
        bar_x, bar_y, bar_w, bar_h = 560, 830, 620, 40
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (25, 30, 38), -1)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 90, 105), 2)

        fill_w = int(bar_w * min(1.0, max(0.0, p_nok)))
        fill_color = (40, 220, 50) if p_nok < 0.28 else (30, 40, 240)
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x+2, bar_y+2), (bar_x + fill_w, bar_y + bar_h - 2), fill_color, -1)

        # Threshold marker at 28%
        thresh_x = bar_x + int(bar_w * 0.28)
        cv2.line(canvas, (thresh_x, bar_y - 10), (thresh_x, bar_y + bar_h + 10), (0, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "28% THRESHOLD", (thresh_x - 65, bar_y + bar_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        # Defect risk text
        cv2.putText(canvas, f"P(NOK) Score: {p_nok:.1%}", (bar_x, bar_y + bar_h + 65), cv2.FONT_HERSHEY_DUPLEX, 0.8, fill_color, 2, cv2.LINE_AA)
        
        # Section 3: Cumulative Production Counters
        cv2.putText(canvas, "CONVEYOR PRODUCTION METRICS", (1260, 790), cv2.FONT_HERSHEY_DUPLEX, 0.7, (180, 195, 210), 1, cv2.LINE_AA)
        
        cv2.putText(canvas, f"Total Inspected: {inspected_count}", (1260, 835), cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Approved (OK):  {ok_count}", (1260, 875), cv2.FONT_HERSHEY_DUPLEX, 0.85, (40, 220, 50), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Rejected (NOK): {nok_count}", (1260, 915), cv2.FONT_HERSHEY_DUPLEX, 0.85, (40, 50, 255), 2, cv2.LINE_AA)

        pass_rate = (ok_count / inspected_count * 100) if inspected_count > 0 else 100.0
        cv2.putText(canvas, f"Approval Rate: {pass_rate:.1f}%", (1260, 955), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 220, 255), 2, cv2.LINE_AA)

        # Write frame to video
        out_writer.write(canvas)

        if (f_idx + 1) % 100 == 0:
            print(f"  Processed {f_idx + 1}/{num_frames} frames ({(f_idx+1)/num_frames*100:.0f}%)...")

    cap_front.release()
    cap_bl.release()
    cap_br.release()
    out_writer.release()
    print(f"Successfully generated: {output_name}\n")

if __name__ == '__main__':
    # 1. Generate 14_55 (Test recording demo, first 900 frames ~ 39s)
    build_demo_video(
        prefix='14_55',
        video_dir='14_55',
        passage_json='passage_frames_14_55.json',
        gt_file=os.path.join('14_55', '14_55_ground_truth_ai_app.xlsx'),
        start_frame=0,
        num_frames=900,
        output_name='inspection_14_55_demo.mp4'
    )

    # 2. Generate 14_43 (Train recording demo, frames 1000 to 1900 ~ 39s, includes first NOK cylinder at frame 1460)
    build_demo_video(
        prefix='14_43',
        video_dir='14_43',
        passage_json='passage_frames_14_43.json',
        gt_file=os.path.join('14_43', '14_43_ground_truth_ai_app.xlsx'),
        start_frame=1000,
        num_frames=900,
        output_name='inspection_14_43_demo.mp4'
    )
