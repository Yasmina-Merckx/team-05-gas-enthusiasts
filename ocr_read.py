"""
Read the TARE weight and the (re)certification YEAR of every bottle with OCR (EasyOCR), using the crops that
multicam_ids.py saved per global ID, and compare with the ground truth (match_logfile.py output).

Per crop:   upscale + CLAHE contrast -> EasyOCR -> text pieces with boxes.
Lines:      pieces on the same text line are joined ("15." + "9kG" -> "15. 9kG"), because EasyOCR often splits
            one stamp into several pieces.
Parsing:    see parse_line(). Year = 4 digits 2000..2045 (O->0, I->1, S->5, B->8 fixed first).
            Tare = number with one decimal 9.0..20.0 ("10.7", "10,7", "11.,5", "15. 9kG").
            "10 9KC" (decimal point lost, followed by KG) is read as 10.9.
            Second layout "TARE 10.64KG 2039": two decimals / lost point ("1064KG", "105 KG", "TARE 1054") and a
            leading 1 misread as 7/4/J ("70.6 KG"), accepted ONLY with KG directly after or TARE directly before.
            Votes use the tare rounded to 0.1 kg; the output is the mean of the two-decimal readings, if any.
            On lines with a STICKER word (propaan / butaan / EUR sign / netto) the net weights 10.5 and 12.5 are
            not used as tare: the sticker shows the NET weight, not the tare (lecturer, WS6).
            A tare on a line with KG / TARA / TARE counts 1.5x.
Per bottle: one vote per value per crop, weighted by OCR confidence, over all crops (and cameras).
            Default rule (majority): the most-voted value needs >= --min-votes crops AND more than --min-share
            (50%) of all votes for that bottle; otherwise '?'. With many crops, 2 agreeing misreads are
            otherwise enough to output a wrong year.

Usage:
    python ocr_read.py multicam_14_55 --match match_14_55.csv --per-id 30 --out ocr_14_55.csv --log ocr_crops_14_55.csv
    python ocr_read.py multicam_14_55 --match match_14_55.csv --cameras front --out ocr_front.csv
    python ocr_read.py multicam_14_55 --match match_14_55.csv --ids 2-20 --save-debug ocr_debug --out ocr_test.csv
"""
import argparse
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})
YEAR_RE = re.compile(r"(?<!\d)(20[0-4]\d)(?!\d)")
TARE_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[.,]+\s*(\d)(?!\d)")
STICKER_RE = re.compile(r"PROPA|BUTA|PROPANE|BUTANE|NETT|NET\b|€", re.I)
TARE_CTX_RE = re.compile(r"K\s?[G6C]|TAR[AE]", re.I)
TARE_NODOT_RE = re.compile(r"(?<!\d)(\d{2})\s+[A-Z]?(\d)\s?K\s?[GC6]")   # "10 9KC", "10 J9Kc": decimal point lost
NET_WEIGHTS = {10.5, 12.5}                                                   # propane / butane net weight on stickers
# Second print layout "TARE 10.64KG 2039": two decimals, and the decimal point is often lost ("1064KG", "105 KG").
# Only trusted with KG DIRECTLY after or TARE/TARA DIRECTLY before: the same line carries "UN1965 10.49 01.04".
# Integer part 10-19; a leading 1 misread as 7 / 4 / J is accepted only in front of a 0 ("70.6 KG" -> 10.6).
# (?!1965): UN1965 (LPG UN number, on every bottle) must never become 19.65 kg, even when OCR drops the "UN".
_T2 = r"(?!1965)(1\d|[74J]0)(?:\s*[.,]+\s*|)(\d)(\d)?"                      # "10.64" "10.6" "1064" "105" "70.6"
TARE_KG2_RE = re.compile(r"(?<![\w.,])" + _T2 + r"\s?['.,]?\s?K\s?[GC6]")
TARE_TAR2_RE = re.compile(r"TAR[AE]\W{0,3}" + _T2 + r"(?![\d.,])")


def _tare2(a, b, c):
    """Regex groups of TARE_KG2_RE / TARE_TAR2_RE -> tare in kg (one or two decimals)."""
    return float(f"1{a[1]}.{b}{c}" if a[0] in "74J" else f"{a}.{b}{c}")


def tare_key(v):
    """Votes are counted on the tare rounded to 0.1 kg, so "10.64" and "10.6" support each other."""
    return round(v + 1e-9, 1)


def parse_line(text):
    """One text line -> (years, tares, is_sticker, has_tare_context). Tares may have two decimals (10.64)."""
    sticker = bool(STICKER_RE.search(text))
    ctx = bool(TARE_CTX_RE.search(text))
    t = text.translate(FIX)
    years = set()
    for s in (t, t.replace(" ", "")):                     # "20 34" -> "2034" as well
        years.update(int(y) for y in YEAR_RE.findall(s) if 2000 <= int(y) <= 2045)
    found = [float(f"{int(a)}.{b}") for a, b in TARE_RE.findall(t) + TARE_NODOT_RE.findall(t.upper())]
    found += [_tare2(*g) for rx in (TARE_KG2_RE, TARE_TAR2_RE) for g in rx.findall(t.upper())]
    tares = {round(v, 2) for v in found
             if 9.0 <= v <= 20.0 and not (sticker and tare_key(v) in NET_WEIGHTS)}   # real tares: 10.5-19.5 kg
    return years, tares, sticker, ctx


def pick_tare(votes, fine, min_votes, rule="single", min_share=0.5):
    """votes: {tare rounded to 0.1: [weight per crop]}, fine: {same key: [two-decimal readings]}.
    The winner is chosen on the 0.1 kg values (pick()); when two-decimal readings ("10.64") support it,
    their mean is output instead (better RMSE), otherwise the 0.1 kg value itself."""
    v, n = pick(votes, min_votes, rule, min_share)
    if v != "?" and fine.get(v):
        v = round(float(np.mean(fine[v])), 2)
    return v, n


def parse(text):
    """Backwards-compatible helper: (years, tares) of one text piece."""
    y, t, _, _ = parse_line(text)
    return sorted(y), sorted(t)


def group_lines(res):
    """EasyOCR results [(box, text, conf)] -> list of (line_text, mean_conf), pieces on one line joined by x."""
    items = []
    for box, text, conf in res:
        p = np.array(box, dtype=float)
        items.append({"x0": p[:, 0].min(), "x1": p[:, 0].max(), "cy": p[:, 1].mean(),
                      "h": max(1.0, p[:, 1].max() - p[:, 1].min()), "text": text, "conf": conf})
    items.sort(key=lambda d: d["cy"])
    lines = []
    for it in items:
        for ln in lines:
            if abs(it["cy"] - ln["cy"]) < 0.5 * max(it["h"], ln["h"]):
                ln["items"].append(it)
                ln["cy"] = np.mean([i["cy"] for i in ln["items"]])
                ln["h"] = max(ln["h"], it["h"])
                break
        else:
            lines.append({"cy": it["cy"], "h": it["h"], "items": [it]})
    out = []
    for ln in lines:
        its = sorted(ln["items"], key=lambda d: d["x0"])
        out.append((" ".join(i["text"] for i in its), float(np.mean([i["conf"] for i in its]))))
    return out


def preprocess(img, min_h):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.shape[0] < min_h:
        s = min_h / g.shape[0]
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)


def straighten(gray, box, pad=0.15, height=64):
    """Cut a (tilted) text box out of the image and warp it to a horizontal strip of fixed height.
    The print follows the curved shoulder and is often tilted 20-60 degrees.
    Corners may come in any order (YOLO-OBB, EasyOCR): they are sorted clockwise first, otherwise the strip
    can come out MIRRORED, which no OCR can read. The long side becomes the strip's width."""
    p = np.array(box, dtype=np.float32).reshape(4, 2)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]      # clockwise on screen (y points down)
    if np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[2] - p[1]):     # make p0->p1 the long side
        p = np.roll(p, -1, axis=0)
    w = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3]))
    h = max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1]))
    if w < 8 or h < 8:
        return None
    if (p[1] - p[0])[0] < 0:                                          # start on the left: text not upside down
        p = np.roll(p, 2, axis=0)
    u = (p[1] - p[0]) / max(1e-6, np.linalg.norm(p[1] - p[0]))      # along the text
    v = (p[3] - p[0]) / max(1e-6, np.linalg.norm(p[3] - p[0]))      # across the text
    d = p - c
    p = c + np.outer(d @ u, u) * (1 + pad) + np.outer(d @ v, v) * (1 + 2 * pad)   # margin in the box's own axes
    W = int(round(height * w / h))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, height - 1], [0, height - 1]], dtype=np.float32)
    return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(p.astype(np.float32), dst), (W, height),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def join_dots(strip):
    """Inkjet print is a dot matrix; closing the gaps between dots turns them into strokes the recogniser knows."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(cv2.GaussianBlur(strip, (3, 3), 0), cv2.MORPH_CLOSE, k)


def second_pass(reader, gray, res, max_boxes=15):
    """Re-read every detected box: straightened, with and without dot joining, digits/KG only.
    Returns extra (box, text, conf) items, keeping the original box so line grouping still works."""
    extra = []
    for box, text, conf in sorted(res, key=lambda r: -r[2])[:max_boxes]:
        strip = straighten(gray, box)
        if strip is None:
            continue
        for img in (strip, join_dots(strip), 255 - join_dots(strip)):
            for _, t, c in reader.recognize(img, allowlist="0123456789.,KGkg", detail=1):
                if t.strip():
                    extra.append((box, t, c))
    return extra


def paddle_read(ocr, gray):
    """PaddleOCR 3.x on one image -> same format as EasyOCR: [(box, text, conf)]."""
    out = []
    for r in ocr.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)):
        for poly, t, c in zip(r["rec_polys"], r["rec_texts"], r["rec_scores"]):
            out.append((np.array(poly).tolist(), t, float(c)))
    return out


def print_regions(model, img, conf):
    """Run the print/sticker detector on one crop -> (print polygons, sticker polygons), each a 4x2 array.
    Works with an oriented-box model (YOLO-OBB, best) and with a normal box model."""
    r = model(img, conf=conf, verbose=False)[0]
    names = r.names
    polys, classes = [], []
    if getattr(r, "obb", None) is not None and len(r.obb):
        polys = list(r.obb.xyxyxyxy.cpu().numpy())
        classes = r.obb.cls.cpu().numpy().astype(int).tolist()
    elif r.boxes is not None and len(r.boxes):
        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32))
            classes.append(c)
    prints = [p for p, c in zip(polys, classes) if names[c] == "print"]
    stickers = [p for p, c in zip(polys, classes) if names[c] == "sticker"]
    return prints, stickers


def strip_variants(img):
    """Extra versions of one print strip: dots joined, inverted (dark text on light), sharpened, bigger."""
    jd = join_dots(img)
    sharp = cv2.addWeighted(img, 1.8, cv2.GaussianBlur(img, (0, 0), 2), -0.8, 0)
    big = cv2.resize(img, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    return [jd, 255 - img, sharp, big]


def read_print_strip(read_fn, gray, poly, oriented, height=96, variants=False):
    """Cut the print out (straightened when the box is oriented), enlarge it, read it in both directions
    (an oriented box does not know which end is the start) and keep the reading with the most confidence.
    For a normal box the text inside can still be tilted, so a few rotations are tried instead."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    if oriented:
        strip = straighten(gray, poly, pad=0.12, height=height)
        cands = [] if strip is None else [strip, cv2.rotate(strip, cv2.ROTATE_180)]
    else:
        x0, y0 = np.floor(poly.min(axis=0)).astype(int)
        x1, y1 = np.ceil(poly.max(axis=0)).astype(int)
        cut = gray[max(0, y0):y1, max(0, x0):x1]
        if cut.size == 0:
            return []
        s = max(1.0, 3 * height / max(1, min(cut.shape)))
        cut = cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        cands = []
        for ang in (-40, -20, 0, 20, 40):
            h, w = cut.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            cands.append(cv2.warpAffine(cut, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    best, best_score, best_img = [], -1.0, None
    for c in cands:
        im = clahe.apply(c)
        res = read_fn(im)
        score = sum(conf for _, _, conf in res)
        if score > best_score:
            best, best_score, best_img = res, score, im
    if variants and best_img is not None:      # more chances to read the same strip (all voted, per crop once)
        for v in strip_variants(best_img):
            best = best + read_fn(v)
    return best


def pick(votes, min_votes, rule="majority", min_share=0.5):
    """votes: {value: [weight, ...]} (one entry per crop) -> (value or '?', n_votes).
    majority: the most-voted value, if it has >= min_votes crops AND more than min_share of all votes
              (a misread like 2034 next to 2032 x7, or a lone 2040, is then rejected instead of trusted)
    latest:   the largest value with >= min_votes crops (v2/v3 rule)
    votes:    the value with the highest total confidence and >= min_votes crops"""
    if not votes:
        return "?", 0
    total = sum(len(w) for w in votes.values())
    if rule == "single":                       # majority, or ONE vote when it is the only value seen at all
        v, w = max(votes.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
        ok = (len(w) >= min_votes and len(w) / total > min_share) or (len(votes) == 1 and len(w) >= 1)
        return (v if ok else "?"), len(w)
    if rule == "majority":
        v, w = max(votes.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
        ok = len(w) >= min_votes and len(w) / total > min_share
        return (v if ok else "?"), len(w)
    ok = {v: w for v, w in votes.items() if len(w) >= min_votes}
    if not ok:
        return "?", max(len(w) for w in votes.values())
    v = max(ok) if rule == "latest" else max(ok.items(), key=lambda kv: sum(kv[1]))[0]
    return v, len(ok[v])


def parse_ids(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def num(s):
    return pd.to_numeric(s, errors="coerce")


def evaluate(res, log):
    """Print coverage / precision vs the Excel, and which camera actually shows the values."""
    gy, oy = num(res.year), num(res.ocr_year)
    keep = res.status.notna() & (gy != 1900)                       # matched, not a placeholder row

    def line(name, ours, truth, tol):
        k = keep & truth.notna()
        read = k & ours.notna()
        right = read & ((ours - truth).abs() <= tol)
        false_read = keep & truth.isna() & ours.notna()
        both_unread = keep & truth.isna() & ours.isna()
        agree = (right.sum() + both_unread.sum()) / max(1, keep.sum())
        print(f"{name:13s} readable {int(k.sum()):3d} | read {int(read.sum()):3d} ({read.sum() / max(1, k.sum()):4.0%})"
              f" | correct {int(right.sum()):3d} ({right.sum() / max(1, read.sum()):4.0%} of read,"
              f" {right.sum() / max(1, k.sum()):4.0%} of readable) | wrong {int((read & ~right).sum())}"
              f" | read while Excel '?': {int(false_read.sum())} | agrees with operator overall {agree:.0%}")

    print("\n== OCR vs ground truth (matched bottles, placeholder rows skipped)")
    line("year", oy, gy, 0)
    line("tare (tarra)", num(res.ocr_tare), num(res.tarra), 0.1)
    if "Pr_Tare_KG" in res:
        line("tare (Pr_Tare)", num(res.ocr_tare), num(res.Pr_Tare_KG), 0.1)

    if log is not None and len(log):
        L = log.merge(res[["global_id", "year", "tarra"]], on="global_id", how="left")
        L["g_year"], L["g_tare"] = num(L.year), num(L.tarra)
        L["year_seen"] = [str(int(y)) in str(ys).split(";") if y == y else np.nan for y, ys in zip(L.g_year, L.years)]
        L["tare_seen"] = [f"{t:.1f}" in str(ts).split(";") if t == t else np.nan for t, ts in zip(L.g_tare, L.tares)]
        print("\n== Per camera: share of crops in which the correct value was found")
        for cam, g in L.groupby("camera"):
            ys, ts = g.year_seen.dropna(), g.tare_seen.dropna()
            print(f"{cam:12s} crops {len(g):5d} | year found in {ys.mean():5.1%} | tare found in {ts.mean():5.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="multicam_ids.py output folder (crops_index.csv + crops/)")
    ap.add_argument("--match", help="match_*.csv from match_logfile.py, to compare with the Excel year/tarra")
    ap.add_argument("--out", default="ocr.csv")
    ap.add_argument("--log", help="also save every crop's OCR lines and found values to this CSV")
    ap.add_argument("--per-id", type=int, default=30, help="max crops per bottle, spread over the cameras (default 30)")
    ap.add_argument("--cameras", help="only these cameras, e.g. front or front,back_left")
    ap.add_argument("--middle", type=float, default=1.0,
                    help="only use crops from the middle part of each visit, e.g. 0.6 = middle 60%% (default 1.0 = all)")
    ap.add_argument("--min-votes", type=int, default=2, help="crops that must agree (default 2)")
    ap.add_argument("--min-share", type=float, default=0.5,
                    help="majority rule: winner needs more than this share of all votes (default 0.5)")
    ap.add_argument("--tare-rule", choices=["single", "majority"], default="single",
                    help="single (default): majority vote, or one vote when no other tare was seen at all "
                         "(+15 tares on 14_43/14_55, none too high); majority: at least --min-votes")
    ap.add_argument("--year-rule", choices=["majority", "latest", "votes"], default="majority",
                    help="majority (default), latest (v2/v3) or votes")
    ap.add_argument("--min-height", type=int, default=800, help="upscale crops to at least this height (default 800)")
    ap.add_argument("--select", choices=["spread", "sharp"], default="spread",
                    help="which crops per camera: evenly spread in time (default) or the sharpest (least motion blur)")
    ap.add_argument("--text-threshold", type=float, default=0.5, help="EasyOCR text_threshold (default 0.5; EasyOCR own default 0.7)")
    ap.add_argument("--low-text", type=float, default=0.3, help="EasyOCR low_text (default 0.3; EasyOCR own default 0.4)")
    ap.add_argument("--mag-ratio", type=float, default=1.0, help="EasyOCR mag_ratio: enlarge before text detection (default 1.0)")
    ap.add_argument("--second-pass", action="store_true",
                    help="experimental: re-read each detected box straightened + dots joined + digits only (slower)")
    ap.add_argument("--engine", choices=["easyocr", "paddle"], default="easyocr",
                    help="OCR engine (paddle: pip install paddlepaddle paddleocr)")
    ap.add_argument("--print-model", help="YOLO model that finds the 'print' (tare/year inkjet line) and 'sticker' "
                    "on a crop; OCR then reads only the straightened, enlarged print (train it with train_print.py)")
    ap.add_argument("--print-conf", type=float, default=0.25, help="confidence for the print detector (default 0.25)")
    ap.add_argument("--strip-variants", action="store_true",
                    help="with --print-model: also read each print strip with dots joined, inverted, sharpened and "
                         "enlarged (more chances per strip, slower)")
    ap.add_argument("--combine", action="store_true",
                    help="with --print-model: also read the whole crop as before, but drop text inside sticker boxes, "
                         "and vote over both")
    ap.add_argument("--ids", help="only these global IDs, e.g. 2-20,35")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--model-dir", default="easyocr_models",
                    help="where the OCR engines store their downloaded models (default ./easyocr_models, not in git)")
    ap.add_argument("--save-debug", metavar="DIR", help="save preprocessed crops with the read text drawn on them")
    ap.add_argument("--eval-only", action="store_true", help="skip OCR, re-evaluate --out (+ --log) against --match")
    a = ap.parse_args()

    if a.eval_only:
        res = pd.read_csv(a.out)
        log = pd.read_csv(a.log) if a.log and os.path.exists(a.log) else None
        if a.match:
            res = res.drop(columns=[c for c in ("status", "year", "tarra", "Pr_Tare_KG") if c in res])
            res = res.merge(pd.read_csv(a.match)[["global_id", "status", "year", "tarra", "Pr_Tare_KG"]],
                            on="global_id", how="left")
            evaluate(res, log)
        return

    if a.engine == "paddle":
        # keep PaddleOCR's models/cache in the project folder (Windows may block C:\Users\<name>\.paddlex)
        # Paddle also writes to ~/.cache: point the home folder to the project for this run only
        home = os.path.abspath(os.path.join(a.model_dir, "paddle_home"))
        os.makedirs(home, exist_ok=True)
        os.environ["USERPROFILE"] = os.environ["HOME"] = home
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(home, ".paddlex"))
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("FLAGS_use_mkldnn", "0")    # oneDNN crashes on Windows CPU with PP-OCRv5/6 models
        from paddleocr import PaddleOCR
        kw = dict(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True, lang="en")
        try:
            reader = PaddleOCR(enable_mkldnn=False, **kw)
        except (TypeError, ValueError):
            reader = PaddleOCR(**kw)
    else:
        import easyocr
        os.makedirs(os.path.join(a.model_dir, "user_network"), exist_ok=True)
        reader = easyocr.Reader(["en"], gpu=not a.cpu, model_storage_directory=a.model_dir,
                                user_network_directory=os.path.join(a.model_dir, "user_network"))

    if a.engine == "paddle":
        read_fn = lambda im: paddle_read(reader, im)
    else:
        read_fn = lambda im: reader.readtext(im, text_threshold=a.text_threshold, low_text=a.low_text,
                                             mag_ratio=a.mag_ratio)
    pmodel = None
    if a.print_model:
        from ultralytics import YOLO
        pmodel = YOLO(a.print_model)

    crops = pd.read_csv(os.path.join(a.run_dir, "crops_index.csv"))
    if a.ids:
        crops = crops[crops.global_id.isin(parse_ids(a.ids))]
    if a.cameras:
        crops = crops[crops.camera.isin(a.cameras.split(","))]
    if a.middle < 1.0:                       # bottle centred and still in the middle of its visit: print readable
        crops = crops.sort_values(["global_id", "camera", "frame"])
        n = crops.groupby(["global_id", "camera"]).frame.transform("size")
        pos = (crops.groupby(["global_id", "camera"]).cumcount() + 0.5) / n
        crops = crops[(pos - 0.5).abs() <= a.middle / 2]
    if a.save_debug:
        os.makedirs(a.save_debug, exist_ok=True)

    rows, logrows = [], []
    n_crops_seen = n_crops_print = 0
    for gid, grp in crops.groupby("global_id"):
        grp = grp.sort_values(["camera", "frame"])               # spread the budget over cameras and time
        per_cam = max(1, a.per_id // grp.camera.nunique())
        if a.select == "sharp":                                  # variance of the Laplacian = sharpness
            def sharp(pth):
                im = cv2.imread(os.path.join(a.run_dir, pth.replace("\\", os.sep)), cv2.IMREAD_GRAYSCALE)
                return -1.0 if im is None else float(cv2.Laplacian(im, cv2.CV_64F).var())
            grp = grp.assign(_sharp=grp.crop_path.map(sharp))
            sel = pd.concat([g.nlargest(per_cam, "_sharp") for _, g in grp.groupby("camera")])
        else:
            sel = pd.concat([g.iloc[np.linspace(0, len(g) - 1, min(per_cam, len(g))).astype(int)]
                             for _, g in grp.groupby("camera")])
        yv, tv, tf = defaultdict(list), defaultdict(list), defaultdict(list)
        for _, c in sel.iterrows():
            img = cv2.imread(os.path.join(a.run_dir, c.crop_path.replace("\\", os.sep)))
            if img is None:
                continue
            if pmodel is not None:                             # read only the detected print strips
                prints, stickers = print_regions(pmodel, img, a.print_conf)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                oriented = getattr(pmodel, "task", "") == "obb"
                strips = [read_print_strip(read_fn, gray, p, oriented, variants=a.strip_variants) for p in prints]
                n_crops_seen += 1
                n_crops_print += bool(prints)
                if a.save_debug and oriented:
                    for k, p in enumerate(prints):
                        st = straighten(gray, p, pad=0.12, height=96)
                        if st is not None:
                            cv2.imwrite(os.path.join(a.save_debug, f"ID{int(gid):03d}_{c.camera}_f{int(c.frame):06d}"
                                                                    f"_strip{k}.jpg"), st)
                lines = [ln for res_s in strips for ln in group_lines(res_s)]
                res = [r_ for res_s in strips for r_ in res_s]
                pre = gray
                if a.combine:                                  # whole crop too, without text that sits on a sticker
                    pre = preprocess(img, a.min_height)
                    sc = pre.shape[0] / img.shape[0]
                    st_polys = [np.array(q, dtype=np.float32) * sc for q in stickers]
                    full = [r_ for r_ in read_fn(pre)
                            if not any(cv2.pointPolygonTest(q, tuple(map(float, np.mean(r_[0], axis=0))), False) >= 0
                                       for q in st_polys)]
                    lines = lines + group_lines(full)
                    res = res + full
            else:
                pre = preprocess(img, a.min_height)
                res = read_fn(pre)
                if a.second_pass and a.engine == "easyocr":
                    res = res + second_pass(reader, pre, res)
                lines = group_lines(res)
                prints, stickers = [], []
            years_c, tares_c, fine_c, stick = {}, {}, defaultdict(set), 0
            for text, conf in lines:
                ys, ts, sticker, ctx = parse_line(text)
                stick += sticker
                for y in ys:
                    years_c[y] = max(years_c.get(y, 0), conf)
                for t in ts:
                    k = tare_key(t)                              # one vote per 0.1 kg value per crop
                    tares_c[k] = max(tares_c.get(k, 0), conf * (1.5 if ctx else 1.0))
                    if t != k:
                        fine_c[k].add(t)
            for y, w in years_c.items():
                yv[y].append(w)
            for t, w in tares_c.items():
                tv[t].append(w)
            for k, vals in fine_c.items():
                tf[k].extend(vals)
            logrows.append({"global_id": gid, "camera": c.camera, "frame": c.frame,
                            "years": ";".join(map(str, sorted(years_c))),
                            "tares": ";".join(f"{t:.1f}" for t in sorted(tares_c)),
                            "tares_fine": ";".join(f"{v:.2f}" for k in sorted(fine_c) for v in sorted(fine_c[k])),
                            "sticker_lines": stick,
                            "prints_found": len(prints), "lines": " || ".join(t for t, _ in lines)})
            if a.save_debug and pmodel is not None:
                dbg = img.copy()
                for p in prints:
                    cv2.polylines(dbg, [np.array(p, dtype=np.int32)], True, (0, 255, 0), 2)
                for p in stickers:
                    cv2.polylines(dbg, [np.array(p, dtype=np.int32)], True, (0, 0, 255), 2)
                cv2.putText(dbg, " | ".join(t for t, _ in lines)[:60], (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 255), 2)
                cv2.imwrite(os.path.join(a.save_debug, f"ID{int(gid):03d}_{c.camera}_f{int(c.frame):06d}.jpg"), dbg)
            elif a.save_debug:
                dbg = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)
                for box, text, conf in res:
                    p = np.array(box, dtype=np.int32)
                    cv2.polylines(dbg, [p], True, (0, 255, 0), 2)
                    cv2.putText(dbg, f"{text} {conf:.2f}", tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.imwrite(os.path.join(a.save_debug, f"ID{int(gid):03d}_{c.camera}_f{int(c.frame):06d}.jpg"), dbg)
        year, ny = pick(yv, a.min_votes, a.year_rule, a.min_share)
        tare, nt = pick_tare(tv, tf, a.min_votes, a.tare_rule, a.min_share)
        rows.append({"global_id": gid, "ocr_year": year, "year_votes": ny, "ocr_tare": tare, "tare_votes": nt,
                     "crops_read": len(sel),
                     "year_candidates": ";".join(f"{k}:{len(v)}" for k, v in sorted(yv.items())),
                     "tare_candidates": ";".join(f"{k:.1f}:{len(v)}" for k, v in sorted(tv.items()))})
        print(f"ID {int(gid):3d}: year {year!s:>4} ({ny} votes)  tare {tare!s:>4} ({nt} votes)")

    if pmodel is not None:
        print(f"\nPrint detector: a print box was found in {n_crops_print} of {n_crops_seen} crops")
    res = pd.DataFrame(rows)
    log = pd.DataFrame(logrows)
    if a.log:
        log.to_csv(a.log, index=False)
        print(f"Saved per-crop log {a.log}")
    if a.match:
        res = res.merge(pd.read_csv(a.match)[["global_id", "status", "year", "tarra", "Pr_Tare_KG"]],
                        on="global_id", how="left")
        evaluate(res, log)
    res.to_csv(a.out, index=False)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()