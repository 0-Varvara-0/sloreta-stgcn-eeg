from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
from mne.minimum_norm import (
    apply_inverse_raw,
    make_inverse_operator,
    prepare_inverse_operator,
)

PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.io.loader import load_eeg_file  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = DATA_DIR / "processed"
MANIFEST_PATH = OUT_DIR / "manifest.json"
ALL_CONDITIONS = ("fon", "other", "own")

SUBJ_RE = re.compile(r"^(Co_y6_\d+(?:st)?)", re.IGNORECASE)
EC_RE = re.compile(r"^S\s*1$", re.IGNORECASE)
EO_RE = re.compile(r"^S\s*2$", re.IGNORECASE)
ARTIFACT_TYPES = ("eye blink", "muscle artifact", "heart beat", "line noise")


def get_subject_id(filename: str) -> str:
    m = SUBJ_RE.match(filename)
    return m.group(1) if m else Path(filename).stem


def norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def extract_ec_eo_and_boundaries(
    raw: mne.io.BaseRaw,
) -> tuple[list[list[float]], list[list[float]], list[float], float | None]:
    """Извлекает интервалы S 1 (ЗГ/EC), S 2 (ОГ/EO), моменты boundary и время первого события."""
    dur_total = float(raw.times[-1]) if len(raw.times) > 0 else 0.0
    anns = raw.annotations
    if len(anns) == 0:
        return [], [], [], None

    order = np.argsort(anns.onset)
    ec_intervals: list[list[float]] = []
    eo_intervals: list[list[float]] = []
    boundaries: list[float] = []
    first_event_onset: float | None = None

    for k, idx in enumerate(order):
        desc = norm_label(anns.description[idx])
        onset = float(anns.onset[idx])
        ann_dur = float(anns.duration[idx])

        if desc.lower() in ("boundary", "edge"):
            boundaries.append(onset)
            continue

        if first_event_onset is None:
            first_event_onset = onset

        if ann_dur > 0.25:
            end = min(dur_total, onset + ann_dur)
        else:
            next_onset = dur_total
            for nxt in order[k + 1 :]:
                ndesc = norm_label(anns.description[nxt])
                if ndesc.lower() not in ("boundary", "edge"):
                    next_onset = float(anns.onset[nxt])
                    break
            end = min(dur_total, next_onset)

        if end - onset < 0.5:
            continue

        pair = [round(onset, 3), round(end, 3)]
        if EC_RE.match(desc):
            ec_intervals.append(pair)
        elif EO_RE.match(desc):
            eo_intervals.append(pair)

    return ec_intervals, eo_intervals, boundaries, first_event_onset


def shift_intervals(
    intervals: list[list[float]],
    crop_tmin: float,
    new_dur: float,
) -> list[list[float]]:
    shifted: list[list[float]] = []
    for t0, t1 in intervals:
        s0 = max(0.0, round(t0 - crop_tmin, 3))
        s1 = min(round(new_dur, 3), round(t1 - crop_tmin, 3))
        if s1 - s0 >= 0.5:
            shifted.append([s0, s1])
    return shifted


def preprocess_inplace(
    raw: mne.io.BaseRaw,
    l_freq: float,
    h_freq: float,
    notch_freq: float | None,
    ica_sfreq: float,
    use_ica: bool,
    artifact_threshold: float,
) -> dict[str, Any]:
    """Предобработка без лишнего copy(): фильтрация -> CAR -> resample -> ICA + ICLabel."""
    rms_before = float(np.sqrt(np.mean(raw.get_data() ** 2)))
    nyquist = float(raw.info["sfreq"]) / 2.0

    if notch_freq and 0 < notch_freq < nyquist:
        notch_freqs = [f for f in (notch_freq, 2.0 * notch_freq) if f < nyquist]
        raw.notch_filter(freqs=notch_freqs, verbose=False)
        
    ica_hfreq = max(h_freq, 100.0) if (use_ica and min(raw.info["sfreq"], ica_sfreq) > 202.0) else h_freq
    raw.filter(l_freq=l_freq, h_freq=ica_hfreq, fir_design="firwin", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # После ФНЧ 40 Гц ресемплинг до 250 Гц сохраняет весь спектр и в 4 раза снижает RAM/время ICA
    if ica_sfreq > 0 and float(raw.info["sfreq"]) > ica_sfreq:
        raw.resample(ica_sfreq, verbose=False)

    excluded_details: list[dict[str, Any]] = []
    if use_ica:
        if raw.get_montage() is None:
            try:
                montage = mne.channels.make_standard_montage("colin27_1005")
            except ValueError:
                montage = mne.channels.make_standard_montage("standard_1005")
            raw.set_montage(montage, on_missing="ignore", verbose=False)

        from mne.preprocessing import ICA
        from mne_icalabel import label_components

        n_components = min(20, len(raw.ch_names) - 1)
        ica = ICA(
            n_components=n_components,
            method="infomax",
            fit_params=dict(extended=True),
            random_state=42,
            max_iter="auto",
            verbose=False,
        )
        ica.fit(raw, verbose=False)

        ic_labels = label_components(raw, ica, method="iclabel")
        labels = ic_labels["labels"]
        probs = ic_labels["y_pred_proba"]

        exclude_idx: list[int] = []
        for idx, (label, prob) in enumerate(zip(labels, probs)):
            if label in ARTIFACT_TYPES and float(prob) >= artifact_threshold:
                exclude_idx.append(idx)
                excluded_details.append(
                    {
                        "component": int(idx),
                        "type": str(label),
                        "confidence": round(float(prob), 3),
                    }
                )

        if exclude_idx:
            ica.exclude = exclude_idx
            ica.apply(raw, verbose=False)
        del ica

    if ica_hfreq > h_freq:
        raw.filter(l_freq=None, h_freq=h_freq, fir_design="firwin", verbose=False)

    rms_after = float(np.sqrt(np.mean(raw.get_data() ** 2)))
    return {
        "rms_before": rms_before,
        "rms_after": rms_after,
        "sfreq_after_prep": float(raw.info["sfreq"]),
        "used_ica": bool(use_ica),
        "excluded_components": excluded_details,
    }


def load_fsaverage_assets() -> tuple[Path, Any, Any, list[Any], list[str]]:
    print("Загрузка шаблона fsaverage (при первом запуске может скачаться)...")
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent
    src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
    bem = mne.read_bem_solution(
        fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", verbose=False
    )
    labels = mne.read_labels_from_annot(
        subject="fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False
    )
    cortical_labels = sorted(
        [lbl for lbl in labels if not lbl.name.startswith(("unknown", "corpuscallosum"))],
        key=lambda x: x.name,
    )
    roi_names = [lbl.name for lbl in cortical_labels]
    return subjects_dir, src, bem, cortical_labels, roi_names


def compute_sloreta_raw_cached(
    raw: mne.io.BaseRaw,
    fwd_cache: dict[tuple[str, ...], Any],
    src: Any,
    bem: Any,
    cortical_labels: list[Any],
    snr: float,
    target_sfreq: float,
    chunk_sec: float,
) -> tuple[np.ndarray, float]:
    """Считает сырую (знаковую, без clip/zscore) матрицу sLORETA (68, T) с кэшем fwd."""
    if float(raw.info["sfreq"]) > target_sfreq:
        raw.resample(target_sfreq, verbose=False)

    if raw.get_montage() is None:
        raw.set_montage(
            mne.channels.make_standard_montage("standard_1005"),
            on_missing="ignore",
            verbose=False,
        )

    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj(verbose=False)

    ch_key = tuple(raw.ch_names)
    if ch_key not in fwd_cache:
        print("  Построение прямого оператора (fwd) — кэшируется для остальных файлов...")
        fwd_cache[ch_key] = mne.make_forward_solution(
            raw.info,
            trans="fsaverage",
            src=src,
            bem=bem,
            eeg=True,
            mindist=5.0,
            n_jobs=1,
            verbose=False,
        )
    fwd = fwd_cache[ch_key]

    noise_cov = mne.compute_raw_covariance(raw, verbose=False)
    noise_cov = mne.cov.regularize(noise_cov, raw.info, eeg=0.05, verbose=False)
    inv = make_inverse_operator(raw.info, fwd, noise_cov, loose=0.2, depth=0.8, verbose=False)
    lambda2 = 1.0 / (snr ** 2)
    inv_prepared = prepare_inverse_operator(
        inv, nave=1, lambda2=lambda2, method="sLORETA", verbose=False
    )

    chunk_samples = max(1, int(round(chunk_sec * float(raw.info["sfreq"]))))
    roi_chunks: list[np.ndarray] = []
    for start in range(0, raw.n_times, chunk_samples):
        stop = min(start + chunk_samples, raw.n_times)
        stc_chunk = apply_inverse_raw(
            raw,
            inv_prepared,
            lambda2=lambda2,
            method="sLORETA",
            start=start,
            stop=stop,
            pick_ori="normal",
            prepared=True,
            verbose=False,
        )
        roi_chunk = mne.extract_label_time_course(
            stc_chunk, cortical_labels, fwd["src"], mode="mean_flip", verbose=False
        )
        roi_chunks.append(roi_chunk.astype(np.float32))
        del stc_chunk

    roi_data = np.concatenate(roi_chunks, axis=1).astype(np.float32, copy=False)
    return roi_data, float(raw.info["sfreq"])


def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"version": 1, "roi_names": [], "items": {}}


def save_manifest_atomic(manifest: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, MANIFEST_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Пакетная предобработка и расчёт sLORETA (68 ROI)")
    parser.add_argument("--cond", nargs="+", choices=ALL_CONDITIONS, default=list(ALL_CONDITIONS))
    parser.add_argument("--subject", nargs="+", default=None, help="Фильтр по ID, напр. Co_y6_003")
    parser.add_argument("--limit", type=int, default=0, help="Макс. число файлов к обработке (0 = все)")
    parser.add_argument("--force", action="store_true", help="Пересчитать даже если .npy уже есть")
    parser.add_argument("--no-ica", action="store_true", help="Пропустить ICA + ICLabel")
    parser.add_argument("--lfreq", type=float, default=1.0)
    parser.add_argument("--hfreq", type=float, default=40.0)
    parser.add_argument("--notch", type=float, default=50.0)
    parser.add_argument("--ica-sfreq", type=float, default=250.0)
    parser.add_argument("--target-sfreq", type=float, default=128.0)
    parser.add_argument("--snr", type=float, default=3.0)
    parser.add_argument("--chunk-sec", type=float, default=10.0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    tasks: list[tuple[str, str, Path]] = []
    subj_filter = {s.lower() for s in args.subject} if args.subject else None
    for cond in args.cond:
        cond_dir = DATA_DIR / cond
        if not cond_dir.exists():
            print(f"ПРОПУСК: папка {cond_dir} не найдена")
            continue
        for set_path in sorted(p for p in cond_dir.iterdir() if p.suffix.lower() == ".set"):
            sid = get_subject_id(set_path.name)
            if subj_filter is not None and sid.lower() not in subj_filter:
                continue
            tasks.append((cond, sid, set_path))

    if not tasks:
        print("Нет подходящих .set файлов.")
        return

    _, src, bem, cortical_labels, roi_names = load_fsaverage_assets()
    manifest["roi_names"] = roi_names
    manifest["params"] = {
        "l_freq": args.lfreq,
        "h_freq": args.hfreq,
        "notch_freq": args.notch,
        "ica_sfreq": args.ica_sfreq,
        "use_ica": not args.no_ica,
        "artifact_threshold": 0.80,
        "target_sfreq": args.target_sfreq,
        "snr": args.snr,
        "chunk_sec": args.chunk_sec,
        "roi_saved_raw_signed": True,
    }
    fwd_cache: dict[tuple[str, ...], Any] = {}

    processed_now = 0
    skipped = 0
    errors = 0

    for idx, (cond, sid, set_path) in enumerate(tasks, 1):
        item_key = f"{cond}/{sid}"
        cond_out = OUT_DIR / cond
        cond_out.mkdir(parents=True, exist_ok=True)
        npy_path = cond_out / f"{sid}_sloreta_68roi.npy"
        rel_npy = npy_path.relative_to(PROJECT_ROOT).as_posix()

        if not args.force and npy_path.exists() and item_key in manifest.get("items", {}):
            print(f"[{idx}/{len(tasks)}] SKIP {item_key} (уже готов: {npy_path.name})")
            skipped += 1
            continue

        if args.limit > 0 and processed_now >= args.limit:
            print(f"\nДостигнут лимит --limit {args.limit}. Остановка.")
            break

        t_start_wall = time.perf_counter()
        print(f"\n[{idx}/{len(tasks)}] START {item_key} <- {set_path.name}")
        raw = None
        try:
            raw = load_eeg_file(set_path)
            if not isinstance(raw, mne.io.BaseRaw):
                raise TypeError(f"Ожидался BaseRaw, получено {type(raw).__name__}")

            orig_sfreq = float(raw.info["sfreq"])
            orig_dur = float(raw.times[-1]) if len(raw.times) > 0 else 0.0
            ec_ints, eo_ints, boundaries, first_ev = extract_ec_eo_and_boundaries(raw)

            crop_tmin = 0.0
            warnings_list: list[str] = []
            # Если boundary стоит строго до первого события S 1 / S 2, обрезаем его до фильтрации
            if boundaries and first_ev is not None:
                early_bnds = [b for b in boundaries if b + 0.5 < first_ev]
                late_bnds = [b for b in boundaries if b + 0.5 >= first_ev]
                if early_bnds:
                    crop_tmin = min(max(early_bnds) + 0.1, first_ev - 2.0)
                    crop_tmin = max(0.0, round(crop_tmin, 3))
                    raw.crop(tmin=crop_tmin, verbose=False)
                    new_dur = float(raw.times[-1])
                    ec_ints = shift_intervals(ec_ints, crop_tmin, new_dur)
                    eo_ints = shift_intervals(eo_ints, crop_tmin, new_dur)
                    print(f"  Crop boundary до S 1: tmin={crop_tmin:.2f}s (новая длит. {new_dur:.1f}s)")
                if late_bnds:
                    warnings_list.append(f"boundary внутри записи: {[round(b, 2) for b in late_bnds]}")

            for tag, segs in (("S 1 (EC)", ec_ints), ("S 2 (EO)", eo_ints)):
                for s0, s1 in segs:
                    if s1 - s0 > 150.0:
                        warnings_list.append(
                            f"длинный блок {tag}: {s0:.1f}-{s1:.1f}s ({s1 - s0:.1f}s)"
                        )

            prep_info = preprocess_inplace(
                raw=raw,
                l_freq=args.lfreq,
                h_freq=args.hfreq,
                notch_freq=args.notch if args.notch > 0 else None,
                ica_sfreq=args.ica_sfreq,
                use_ica=not args.no_ica,
                artifact_threshold=0.80,
            )

            roi_data, out_sfreq = compute_sloreta_raw_cached(
                raw=raw,
                fwd_cache=fwd_cache,
                src=src,
                bem=bem,
                cortical_labels=cortical_labels,
                snr=args.snr,
                target_sfreq=args.target_sfreq,
                chunk_sec=args.chunk_sec,
            )

            np.save(npy_path, roi_data)
            elapsed = time.perf_counter() - t_start_wall
            dur_saved = round(roi_data.shape[1] / out_sfreq, 2)

            manifest.setdefault("items", {})[item_key] = {
                "subject_id": sid,
                "condition": cond,
                "source_file": set_path.relative_to(PROJECT_ROOT).as_posix(),
                "npy_file": rel_npy,
                "shape": list(roi_data.shape),
                "orig_sfreq": orig_sfreq,
                "orig_duration_sec": round(orig_dur, 2),
                "crop_tmin_sec": crop_tmin,
                "sfreq": out_sfreq,
                "duration_sec": dur_saved,
                "ec_intervals": ec_ints,
                "eo_intervals": eo_ints,
                "warnings": warnings_list,
                "preprocess": prep_info,
                "elapsed_sec": round(elapsed, 1),
            }
            save_manifest_atomic(manifest)

            n_exc = len(prep_info["excluded_components"])
            warn_str = f" | WARN: {'; '.join(warnings_list)}" if warnings_list else ""
            print(
                f"  DONE {item_key} -> {roi_data.shape} @ {out_sfreq:.0f}Hz | "
                f"ICA excluded: {n_exc} | {elapsed:.1f}s{warn_str}"
            )
            processed_now += 1
        except Exception as exc:
            errors += 1
            print(f"  ERROR {item_key}: {type(exc).__name__}: {exc}")
        finally:
            if raw is not None:
                del raw
            gc.collect()

    print(
        f"\n{'=' * 70}\n"
        f"ГОТОВО: обработано {processed_now}, пропущено {skipped}, ошибок {errors}\n"
        f"Манифест: {MANIFEST_PATH}"
    )


if __name__ == "__main__":
    main()