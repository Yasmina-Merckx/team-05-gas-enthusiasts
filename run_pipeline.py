"""
Run the whole Team 05 pipeline on one recording, from the camera videos to the push/fill decision and the
3 benchmark metrics, with the settings we report. Each step is one of our scripts; this file only chains them.

  1. multicam_ids.py      detect + track the bottles in the 3 side cameras -> one global ID per bottle + crops
  2. match_logfile.py     link every global ID to its ground-truth Excel row (colour-sequence alignment)
  3. add_top_camera.py    sync the top camera and add its crops to every bottle            (skipped with --no-top)
  4. ocr_read.py          read tare and year per bottle (print detector + EasyOCR + voting)
  5. decide.py            classifier OK/NOK + OCR -> PUSH/FILL per bottle             (NO ground truth needed)
  6. benchmark_metrics.py evaluation against the Excel: dangerous overfills, push F3, RMSE (only with --excel)
  7. render_demo.py       demo video with boxes, IDs, OCR values and PUSH/FILL         (only with --demo-start)

Steps 2 and 6 are the evaluation and need the ground-truth Excel; the decision itself (1, 3, 4, 5) does not,
exactly like on the real filling line.

A step whose output already exists is skipped (use --force to redo everything, or delete that output).

Usage (videos named <session>_front_cropped.mp4, _back_left_, _back_right_, _top_ in --videos-dir):
    python run_pipeline.py --session 14_32 --videos-dir D:\\14_32 --excel D:\\14_32\\14_32_ground_truth_ai_app.xlsx
    python run_pipeline.py --session 14_32 --videos-dir D:\\14_32 --excel ... --dry-run     # only print the commands
    python run_pipeline.py --session 14_32 --videos-dir D:\\14_32 --demo-start 60 --demo-duration 90     # + video
Without --excel the pipeline only decides (no evaluation): this is how it would run on the line.
"""
import argparse
import os
import subprocess
import sys

DET = r"runs\detect\primagaz_det_v2\weights\best.pt"
PRINT = r"runs\obb\print_det\weights\best.pt"
CLS = r"runs\classify\primagaz_cls_v1\weights\best.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="recording name, e.g. 13_32")
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--excel", help="ground-truth Excel of this recording")
    ap.add_argument("--front"), ap.add_argument("--back-left"), ap.add_argument("--back-right"), ap.add_argument("--top")
    ap.add_argument("--no-top", action="store_true", help="do not use the top camera")
    ap.add_argument("--sync", choices=["stops", "motion", "hybrid"], default="stops",
                    help="camera sync in multicam_ids.py (stops = original method, used for the official 13_32 run)")
    ap.add_argument("--detector", default=DET)
    ap.add_argument("--print-model", default=PRINT)
    ap.add_argument("--cls-weights", default=CLS)
    ap.add_argument("--threshold", default="0.184", help="classifier P(NOK) threshold (chosen on validation)")
    ap.add_argument("--demo-start", type=float, help="also render a demo video from this second (front-camera time)")
    ap.add_argument("--demo-duration", type=float, default=90.0)
    ap.add_argument("--tag", default="", help="suffix for all output names, e.g. _hybrid, to keep runs apart")
    ap.add_argument("--force", action="store_true", help="redo steps whose output already exists")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args()

    vid = lambda name, given: given or os.path.join(a.videos_dir, f"{a.session}_{name}_cropped.mp4")
    s = a.session + a.tag          # output names; the videos are always found by --session
    front, bl, br = vid("front", a.front), vid("back_left", a.back_left), vid("back_right", a.back_right)
    top = vid("top", a.top)
    run = f"multicam_{s}_c25"
    match, ocr, log = f"match_{s}.csv", f"ocr_{s}.csv", f"ocr_crops_{s}.csv"
    decisions = f"decisions_{s}.csv"
    py = sys.executable

    steps = [
        ("1 global IDs + crops", os.path.join(run, "bottles.csv"),
         [py, "multicam_ids.py", a.detector, front, bl, br, "--out", run, "--save-crops", "25", "--no-video",
          "--sync", a.sync]),
    ]
    if a.excel:
        steps.append(("2 link to the Excel", match,
                      [py, "match_logfile.py", run, a.excel, "--out", match]))
    if not a.no_top:
        steps.append(("3 top camera", os.path.join(run, "crops_index_sidecams.csv"),
                      [py, "add_top_camera.py", run, front, top, "--n", "25", "--detector", a.detector,
                       "--save-check", f"top_check_{s}.jpg"]))
    ocr_cmd = [py, "ocr_read.py", run, "--middle", "0.6", "--per-id", "45" if a.no_top else "60",
               "--print-model", a.print_model, "--combine", "--tare-rule", "majority", "--out", ocr, "--log", log]
    if a.excel:
        ocr_cmd[3:3] = ["--match", match]
    steps.append(("4 OCR tare + year", ocr, ocr_cmd))
    steps.append(("5 decision PUSH/FILL (no ground truth)", decisions,
                  [py, "decide.py", "--run-dir", run, "--ocr", ocr, "--cls-weights", a.cls_weights,
                   "--threshold", a.threshold, "--name", s]))
    if a.excel:
        steps.append(("6 evaluation against the Excel", None,
                      [py, "benchmark_metrics.py", "--match", match, "--ocr", ocr, "--cls-scores", decisions,
                       "--threshold", a.threshold, "--excel", a.excel, "--name", f"{s}_eval", "--year-optional"]))
    if a.demo_start is not None:
        demo = [py, "render_demo.py", "--run-dir", run, "--decisions", decisions, "--videos", front, bl, br,
                "--detector", a.detector, "--start", str(a.demo_start), "--duration", str(a.demo_duration),
                "--out", f"demo_{s}.mp4"]
        if not a.no_top:
            demo += ["--top", top]
        if a.excel:
            demo += ["--match", match]
        steps.append(("7 demo video", f"demo_{s}.mp4", demo))

    for f in [front, bl, br] + ([] if a.no_top else [top]):
        if not os.path.exists(f) and not a.dry_run:
            raise SystemExit(f"Video not found: {f}  (give it with --front/--back-left/--back-right/--top)")

    for name, output, cmd in steps:
        if output and os.path.exists(output) and not a.force:
            print(f"[skip] step {name}: {output} already exists")
            continue
        print(f"\n[run ] step {name}:\n       " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)
    print("\nDone." if not a.dry_run else "\n(dry run: nothing executed)")


if __name__ == "__main__":
    main()