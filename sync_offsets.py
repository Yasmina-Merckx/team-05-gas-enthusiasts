"""
Camera offsets for multicam_ids.py: motion first, then refined with the bottle stops.

Why: aligning cameras only by their bottle stops can lock one bottle off, because the line
runs at a steady rhythm (seen on 14_32 confirmed with sync_frames.py). The motion
of the whole scene has no such ambiguity, so it picks the right bottle; the stops then fine-tune
the offset, but only within +-refine_s seconds, so they can never jump a whole bottle.

Offsets are in multicam_ids.py's convention: frames ADDED to the other camera
(aligned = frame + offset). best_lag() gives other_time = ref_time + L, so offset = -L * fps.
"""
from add_top_camera import motion_signal, best_lag


def _overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def stop_score(ref, other, d):
    return sum(_overlap(r.start, r.end, o.start + d, o.end + d) for r in ref for o in other)


def refine(ref, other, d0, window, step):
    """Best stop overlap for shifts in d0 +- window (frames); ties go to the shift closest to d0."""
    best_d, best_s = d0, -1
    for d in range(d0 - window, d0 + window + 1, step):
        s = stop_score(ref, other, d)
        if s > best_s or (s == best_s and abs(d - d0) < abs(best_d - d0)):
            best_d, best_s = d, s
    return best_d


def motion_offsets(videos, fps, max_offset_s=15.0):
    """Offset (frames, multicam convention) of every video vs the first, plus the correlations."""
    print("Measuring motion for the camera sync (a few minutes per video)...", flush=True)
    ref, dt, _ = motion_signal(videos[0])
    offs, corrs = [0], [1.0]
    for p in videos[1:]:
        sig, _, _ = motion_signal(p)
        lag, corr = best_lag(ref, sig, dt, max_offset_s)
        offs.append(int(round(-lag * fps)))
        corrs.append(corr)
    return offs, corrs


def hybrid_offsets(videos, visits_per_cam, fps, stop_offsets, step, refine_s=1.0, max_offset_s=15.0,
                   mode="hybrid", names=None):
    """mode 'motion': motion only; 'hybrid': motion, then refined by the stops within +-refine_s."""
    mot, corrs = motion_offsets(videos, fps, max_offset_s)
    out = [0]
    names = names or [str(i) for i in range(len(videos))]
    for c in range(1, len(videos)):
        d = mot[c] if mode == "motion" else refine(visits_per_cam[0], visits_per_cam[c], mot[c],
                                                   int(refine_s * fps), step)
        out.append(d)
        diff = (stop_offsets[c] - d) / fps
        warn = "   <-- WARNING: the stop-only offset differs by more than 1 s" if abs(diff) > 1.0 else ""
        print(f"  sync {names[c]}: stops only {stop_offsets[c] / fps:+.2f} s | motion {mot[c] / fps:+.2f} s "
              f"(corr {corrs[c]:.2f}) | used {d / fps:+.2f} s{warn}")
        if corrs[c] < 0.3:
            print(f"  WARNING: weak motion correlation for {names[c]}; check with sync_frames.py")
    return out