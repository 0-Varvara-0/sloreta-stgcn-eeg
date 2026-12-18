from __future__ import annotations

import gc
import re
import sys
from pathlib import Path

import mne
import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.io.loader import load_eeg_file  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
CONDITIONS = ("fon", "other", "own")
SUBJ_RE = re.compile(r"^(Co_y6_\d+(?:st)?)", re.IGNORECASE)
OCC_CHANNELS = ("O1", "Oz", "O2", "PO3", "POz", "PO4", "P3", "Pz", "P4")


def get_subject_id(filename: str) -> str:
    m = SUBJ_RE.match(filename)
    return m.group(1) if m else filename


def norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def compute_occ_alpha_ratio(
    raw: mne.io.BaseRaw,
    picks: np.ndarray,
    t0: float,
    t1: float,
) -> tuple[float, float] | None:
    sfreq = float(raw.info["sfreq"])
    i0 = max(0, int(round(t0 * sfreq)))
    i1 = min(raw.n_times, int(round(t1 * sfreq)))
    if i1 - i0 < int(sfreq * 2.0):
        return None
    seg = raw.get_data(picks=picks, start=i0, stop=i1)
    nperseg = min(seg.shape[1], int(round(sfreq * 4.0)))
    freqs, psd = signal.welch(seg, fs=sfreq, nperseg=nperseg, axis=1)
    alpha_mask = (freqs >= 8.0) & (freqs <= 13.0)
    broad_mask = (freqs >= 2.0) & (freqs <= 30.0)
    if not np.any(alpha_mask) or not np.any(broad_mask):
        return None
    p_alpha = float(np.mean(psd[:, alpha_mask]))
    p_broad = float(np.mean(psd[:, broad_mask])) + 1e-30
    return p_alpha, p_alpha / p_broad


def main() -> None:
    subjects_by_cond: dict[str, set[str]] = {}
    s1_higher = 0
    s2_higher = 0
    total_compared = 0

    for cond in CONDITIONS:
        cond_dir = DATA_DIR / cond
        if not cond_dir.exists():
            continue
        set_files = sorted(p for p in cond_dir.iterdir() if p.suffix.lower() == ".set")
        subj_set: set[str] = set()
        print(f"\n{'=' * 90}\nПАПКА: {cond} ({len(set_files)} файлов)\n{'=' * 90}")

        for set_path in set_files:
            sid = get_subject_id(set_path.name)
            subj_set.add(sid)

            raw = load_eeg_file(set_path)
            if not isinstance(raw, mne.io.BaseRaw):
                print(f"  {sid} ({set_path.name}): не Raw, пропуск")
                continue

            dur_total = float(raw.times[-1])
            occ_picks = np.array(
                [raw.ch_names.index(ch) for ch in OCC_CHANNELS if ch in raw.ch_names],
                dtype=int,
            )
            anns = raw.annotations
            order = np.argsort(anns.onset)

            ev_rows = []
            by_label: dict[str, list[tuple[float, float]]] = {}
            boundaries = []

            for k, idx in enumerate(order):
                desc = norm_label(anns.description[idx])
                onset = float(anns.onset[idx])
                ann_dur = float(anns.duration[idx])
                if desc.lower() == "boundary":
                    boundaries.append(onset)
                    continue
                if ann_dur > 0.25:
                    end = min(dur_total, onset + ann_dur)
                else:
                    next_onset = dur_total
                    for nxt in order[k + 1 :]:
                        ndesc = norm_label(anns.description[nxt])
                        if ndesc.lower() != "boundary":
                            next_onset = float(anns.onset[nxt])
                            break
                    end = min(dur_total, next_onset)
                by_label.setdefault(desc, []).append((onset, end))
                ev_rows.append(f"{desc} [{onset:.1f}–{end:.1f}s, d={end-onset:.1f}s]")

            alpha_stats = {}
            for lbl in ("S 1", "S 2"):
                segs = by_label.get(lbl, [])
                ratios = []
                for t0, t1 in segs:
                    res = compute_occ_alpha_ratio(raw, occ_picks, t0, t1)
                    if res is not None:
                        ratios.append(res[1])
                if ratios:
                    alpha_stats[lbl] = float(np.mean(ratios))

            cmp_str = ""
            if "S 1" in alpha_stats and "S 2" in alpha_stats:
                r1, r2 = alpha_stats["S 1"], alpha_stats["S 2"]
                total_compared += 1
                if r1 > r2:
                    s1_higher += 1
                    winner = "S 1 > S 2"
                else:
                    s2_higher += 1
                    winner = "S 2 > S 1"
                cmp_str = f" | alpha_ratio: S1={r1:.3f}, S2={r2:.3f} ({winner})"

            bnd_str = f" | BOUNDARY @ {[round(b, 1) for b in boundaries]}" if boundaries else ""
            print(f"  {sid:<12} | dur={dur_total:5.1f}s{cmp_str}{bnd_str}")
            print(f"    events: {' ; '.join(ev_rows)}")

            del raw
            gc.collect()

        subjects_by_cond[cond] = subj_set

    print(f"\n{'=' * 90}")
    all_subj = sorted(set().union(*subjects_by_cond.values()))
    print(f"Уникальных испытуемых всего: {len(all_subj)} -> {all_subj}")
    for cond in CONDITIONS:
        s = subjects_by_cond.get(cond, set())
        missing = sorted(set(all_subj) - s)
        print(f"  {cond}: {len(s)} | отсутствуют: {missing if missing else 'нет'}")

    print(f"\nГде выше затылочный альфа-ритм (8–13 Гц / 2–30 Гц): "
          f"S 1 > S 2 в {s1_higher}/{total_compared}, S 2 > S 1 в {s2_higher}/{total_compared}")


if __name__ == "__main__":
    main()