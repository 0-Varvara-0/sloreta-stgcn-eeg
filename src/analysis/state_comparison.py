from __future__ import annotations

import re
from typing import Any

import mne
import numpy as np
from scipy import ndimage, signal, stats

from src.viz.i18n import translate_roi_name

_EC_PATTERNS = re.compile(
    r"(^ec$|eyes[_\s-]*clos|clos|зг|закрыт|s\s*1\b|^1$|^11$)",
    re.IGNORECASE,
)
_EO_PATTERNS = re.compile(
    r"(^eo$|eyes[_\s-]*open|open|ог|открыт|s\s*2\b|^2$|^12$)",
    re.IGNORECASE,
)

_OCCIPITAL_CHANNELS = {"o1", "o2", "oz", "p3", "p4", "pz", "po3", "po4", "poz"}


def extract_events_summary(
    eeg_data: mne.io.BaseRaw | mne.BaseEpochs,
) -> dict[str, list[tuple[float, float]]]:
    """Извлекает события/аннотации из Raw или Epochs в виде {метка: [(start, end), ...]}."""
    events_map: dict[str, list[tuple[float, float]]] = {}

    if isinstance(eeg_data, mne.io.BaseRaw):
        t_min = float(eeg_data.times[0]) if len(eeg_data.times) > 0 else 0.0
        t_max = float(eeg_data.times[-1]) if len(eeg_data.times) > 0 else 0.0

        anns = eeg_data.annotations
        if len(anns) > 0:
            order = np.argsort(anns.onset)
            onsets = np.asarray(anns.onset)[order]
            durations = np.asarray(anns.duration)[order]
            descriptions = [str(anns.description[i]).strip() for i in order]

            for idx, desc in enumerate(descriptions):
                if not desc or desc.lower() in ("boundary", "edge"):
                    continue
                start = max(t_min, float(onsets[idx]))
                dur = float(durations[idx])
                if dur > 0.25:
                    end = min(t_max, start + dur)
                else:
                    next_start = float(onsets[idx + 1]) if idx + 1 < len(onsets) else t_max
                    end = min(t_max, next_start, start + 180.0)

                if end - start >= 0.5:
                    events_map.setdefault(desc, []).append((start, end))

    elif isinstance(eeg_data, mne.BaseEpochs):
        sfreq = float(eeg_data.info["sfreq"])
        n_times = eeg_data.get_data(picks=[0]).shape[-1]
        epoch_dur = n_times / max(1e-6, sfreq)
        inv_id = {code: name for name, code in eeg_data.event_id.items()}

        for ep_idx, ev_row in enumerate(eeg_data.events):
            code = int(ev_row[2])
            desc = inv_id.get(code, f"Event_{code}")
            start = ep_idx * epoch_dur
            end = (ep_idx + 1) * epoch_dur
            events_map.setdefault(desc, []).append((start, end))

    return events_map


def guess_ec_eo_labels(event_names: list[str]) -> tuple[str | None, str | None]:
    """Подбирает метки для закрытых (EC) и открытых (EO) глаз среди событий файла."""
    ec_label: str | None = None
    eo_label: str | None = None

    for name in event_names:
        if ec_label is None and _EC_PATTERNS.search(name.strip()):
            ec_label = name
        if eo_label is None and _EO_PATTERNS.search(name.strip()):
            eo_label = name

    return ec_label, eo_label


def _otsu_threshold(values: np.ndarray) -> float:
    """Находит оптимальный порог разделения бимодального распределения (метод Оцу)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if len(v) < 4 or np.ptp(v) < 1e-12:
        return float(np.median(v)) if len(v) > 0 else 0.0

    hist, bin_edges = np.histogram(v, bins=64)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]

    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1))[::-1]

    variance_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(variance_between))
    return float(bin_centers[idx])


def auto_detect_ec_eo_from_signal(
    eeg_data: mne.io.BaseRaw | mne.BaseEpochs | None = None,
    roi_data: np.ndarray | None = None,
    roi_names: list[str] | None = None,
    sfreq: float = 128.0,
    t_offset: float = 0.0,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """
    Универсальный детектор состояний ЗГ (EC) и ОГ (EO) без меток в файле:
    вычисляет относительную мощность альфа-ритма (8–13 Гц) в затылочно-теменных
    отведениях (или затылочных зонах sLORETA) и сегментирует запись методом Оцу.
    """
    sig_matrix: np.ndarray | None = None
    fs = float(sfreq)
    start_time = float(t_offset)

    if eeg_data is not None:
        fs = float(eeg_data.info["sfreq"])
        picks = mne.pick_types(eeg_data.info, eeg=True, exclude="bads")
        if len(picks) > 0:
            ch_names = [eeg_data.ch_names[p].strip().lower() for p in picks]
            occ_picks = [
                picks[i] for i, name in enumerate(ch_names) if name in _OCCIPITAL_CHANNELS
            ]
            chosen = occ_picks if occ_picks else picks
            if isinstance(eeg_data, mne.io.BaseRaw):
                sig_matrix = eeg_data.get_data(picks=chosen)
                start_time = float(eeg_data.times[0]) if len(eeg_data.times) > 0 else 0.0
            else:
                ep = eeg_data.get_data(picks=chosen)
                sig_matrix = np.transpose(ep, (1, 0, 2)).reshape(len(chosen), -1)

    if sig_matrix is None and roi_data is not None:
        occ_keywords = ("cuneus", "pericalcarine", "lateraloccipital", "lingual", "precuneus")
        if roi_names:
            idx = [
                i for i, n in enumerate(roi_names)
                if any(k in n.lower() for k in occ_keywords)
            ]
        else:
            idx = []
        sig_matrix = roi_data[idx] if idx else roi_data

    if sig_matrix is None or sig_matrix.shape[1] < int(fs * 2.0):
        return [], []

    n_samples = sig_matrix.shape[1]
    total_dur = n_samples / fs
    win_samples = max(32, int(round(2.0 * fs)))
    step_samples = max(8, int(round(0.5 * fs)))

    alpha_ratios: list[float] = []
    win_centers: list[float] = []

    for pos in range(0, n_samples - win_samples + 1, step_samples):
        seg = sig_matrix[:, pos : pos + win_samples]
        freqs, psd = signal.welch(seg, fs=fs, nperseg=min(win_samples, int(fs * 2.0)), axis=1)
        alpha_mask = (freqs >= 8.0) & (freqs <= 13.0)
        broad_mask = (freqs >= 2.0) & (freqs <= 30.0)
        if not np.any(alpha_mask) or not np.any(broad_mask):
            continue

        p_alpha = np.mean(psd[:, alpha_mask])
        p_broad = np.mean(psd[:, broad_mask]) + 1e-24
        alpha_ratios.append(float(p_alpha / p_broad))
        center_sec = start_time + (pos + 0.5 * win_samples) / fs
        win_centers.append(center_sec)

    if len(alpha_ratios) < 4:
        return [], []

    ratios = np.asarray(alpha_ratios, dtype=np.float64)
    thresh = _otsu_threshold(ratios)
    is_ec = ratios >= thresh

    # Сглаживаем короткие выбросы (медианный фильтр по 5 окнам ~ 2.5 с)
    is_ec_smooth = ndimage.median_filter(is_ec.astype(np.int32), size=5).astype(bool)

    # Если после сглаживания остался только один класс, делим по медиане
    if np.all(is_ec_smooth) or not np.any(is_ec_smooth):
        is_ec_smooth = ratios >= np.median(ratios)

    ec_intervals: list[tuple[float, float]] = []
    eo_intervals: list[tuple[float, float]] = []

    step_sec = step_samples / fs
    seg_start = start_time
    current_state = bool(is_ec_smooth[0])

    for i in range(1, len(is_ec_smooth)):
        state_i = bool(is_ec_smooth[i])
        if state_i != current_state:
            boundary = min(start_time + total_dur, win_centers[i] - 0.5 * step_sec)
            if boundary - seg_start >= 1.0:
                if current_state:
                    ec_intervals.append((round(seg_start, 2), round(boundary, 2)))
                else:
                    eo_intervals.append((round(seg_start, 2), round(boundary, 2)))
            seg_start = boundary
            current_state = state_i

    end_time = round(start_time + total_dur, 2)
    if end_time - seg_start >= 1.0:
        if current_state:
            ec_intervals.append((round(seg_start, 2), end_time))
        else:
            eo_intervals.append((round(seg_start, 2), end_time))

    return ec_intervals, eo_intervals


def _fdr_bh(p_vals: np.ndarray) -> np.ndarray:
    """Поправка на множественные сравнения Бенджамини — Хохберга (FDR)."""
    p = np.asarray(p_vals, dtype=np.float64).ravel()
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked_p = p[order]
    q = ranked_p * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def _extract_band_features(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]],
    fmin: float,
    fmax: float,
    win_sec: float = 2.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    n_rois, n_samples = roi_data.shape
    win_samples = max(16, int(round(win_sec * sfreq)))
    step_samples = max(4, int(round(win_samples * (1.0 - overlap))))

    power_rows: list[np.ndarray] = []
    entropy_rows: list[np.ndarray] = []

    for start_sec, end_sec in intervals:
        i0 = max(0, int(round(start_sec * sfreq)))
        i1 = min(n_samples, int(round(end_sec * sfreq)))
        if i1 - i0 < 16:
            continue

        seg = roi_data[:, i0:i1]
        if seg.shape[1] < win_samples:
            windows = [seg]
        else:
            windows = [
                seg[:, pos : pos + win_samples]
                for pos in range(0, seg.shape[1] - win_samples + 1, step_samples)
            ]

        for w in windows:
            nperseg = min(w.shape[1], max(32, int(round(sfreq * 2.0))))
            freqs, psd = signal.welch(w, fs=sfreq, nperseg=nperseg, axis=1)

            band_mask = (freqs >= fmin) & (freqs <= fmax)
            if not np.any(band_mask):
                nearest = int(np.argmin(np.abs(freqs - 0.5 * (fmin + fmax))))
                band_mask[nearest] = True

            band_power = np.mean(psd[:, band_mask], axis=1)
            log_power_db = 10.0 * np.log10(np.maximum(band_power, 1e-24))
            power_rows.append(log_power_db)

            spec_mask = (freqs >= 1.0) & (freqs <= min(40.0, sfreq * 0.48))
            psd_sub = np.maximum(psd[:, spec_mask], 1e-24)
            prob = psd_sub / np.sum(psd_sub, axis=1, keepdims=True)
            n_bins = max(2, prob.shape[1])
            ent = -np.sum(prob * np.log(prob + 1e-18), axis=1) / np.log(n_bins)
            entropy_rows.append(ent)

    if not power_rows:
        return np.empty((0, n_rois), dtype=np.float64), np.empty((0, n_rois), dtype=np.float64)

    return np.vstack(power_rows), np.vstack(entropy_rows)


def _cross_val_ec_eo_accuracy(X_ec: np.ndarray, X_eo: np.ndarray) -> float | None:
    n_ec, n_eo = X_ec.shape[0], X_eo.shape[0]
    n_splits = min(5, n_ec, n_eo)
    if n_splits < 2:
        return None

    X = np.vstack([X_ec, X_eo])
    y = np.concatenate([np.ones(n_ec, dtype=np.int32), np.zeros(n_eo, dtype=np.int32)])

    rng = np.random.default_rng(42)
    ec_idx = rng.permutation(np.arange(n_ec))
    eo_idx = rng.permutation(np.arange(n_ec, n_ec + n_eo))

    ec_folds = np.array_split(ec_idx, n_splits)
    eo_folds = np.array_split(eo_idx, n_splits)

    correct = 0
    total = 0
    alpha_reg = 10.0

    for fold in range(n_splits):
        test_idx = np.concatenate([ec_folds[fold], eo_folds[fold]])
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_idx] = False

        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_idx], y[test_idx]

        mu = np.mean(X_tr, axis=0, keepdims=True)
        sd = np.std(X_tr, axis=0, keepdims=True) + 1e-8
        X_tr_n = (X_tr - mu) / sd
        X_te_n = (X_te - mu) / sd

        y_target = y_tr.astype(np.float64) * 2.0 - 1.0
        n_feat = X_tr_n.shape[1]
        w = np.linalg.solve(
            X_tr_n.T @ X_tr_n + alpha_reg * np.eye(n_feat),
            X_tr_n.T @ y_target,
        )
        preds = (X_te_n @ w >= 0.0).astype(np.int32)
        correct += int(np.sum(preds == y_te))
        total += len(y_te)

    return (100.0 * correct / total) if total > 0 else None


def compare_ec_eo_states(
    roi_data: np.ndarray,
    sfreq: float,
    roi_names: list[str],
    ec_intervals: list[tuple[float, float]],
    eo_intervals: list[tuple[float, float]],
    fmin: float = 8.0,
    fmax: float = 13.0,
    band_label: str = "Альфа (8–13 Гц)",
    lang: str = "ru",
) -> dict[str, Any]:
    """Сравнивает состояния ЗГ (EC) и ОГ (EO) по 68 зонам sLORETA (критерий Стьюдента + FDR)."""
    X_ec, H_ec = _extract_band_features(roi_data, sfreq, ec_intervals, fmin, fmax)
    X_eo, H_eo = _extract_band_features(roi_data, sfreq, eo_intervals, fmin, fmax)

    if X_ec.shape[0] < 2 or X_eo.shape[0] < 2:
        raise ValueError(
            "Недостаточно данных в интервалах ЗГ или ОГ (нужно минимум 2 окна по 2 с)."
        )

    t_vals, p_vals = stats.ttest_ind(X_ec, X_eo, axis=0, equal_var=False)
    t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    p_vals = np.nan_to_num(p_vals, nan=1.0, posinf=1.0, neginf=1.0)
    p_fdr = _fdr_bh(p_vals)

    mean_ec_db = np.mean(X_ec, axis=0)
    mean_eo_db = np.mean(X_eo, axis=0)
    diff_db = mean_ec_db - mean_eo_db
    suppression_pct = (1.0 - np.power(10.0, -diff_db / 10.0)) * 100.0

    sig_mask = p_fdr < 0.05
    t_map_3d = np.where(sig_mask & (t_vals > 0), t_vals, 0.0).astype(np.float32)
    if np.max(t_map_3d) <= 1e-6:
        t_map_3d = np.maximum(t_vals, 0.0).astype(np.float32)

    top_order = np.argsort(t_vals)[::-1][:10]
    top_regions = []
    for idx in top_order:
        raw_name = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
        top_regions.append(
            {
                "roi_idx": int(idx),
                "raw_name": raw_name,
                "loc_name": translate_roi_name(raw_name, lang=lang, include_raw=False),
                "t_stat": float(t_vals[idx]),
                "p_val": float(p_vals[idx]),
                "p_fdr": float(p_fdr[idx]),
                "suppression_pct": float(suppression_pct[idx]),
            }
        )

    cv_acc = _cross_val_ec_eo_accuracy(X_ec, X_eo)

    return {
        "band_label": band_label,
        "n_windows_ec": int(X_ec.shape[0]),
        "n_windows_eo": int(X_eo.shape[0]),
        "t_values": t_vals,
        "p_values": p_vals,
        "p_fdr": p_fdr,
        "n_significant_fdr": int(np.sum(sig_mask)),
        "t_map_3d": t_map_3d,
        "suppression_pct": suppression_pct,
        "entropy_ec_mean": float(np.mean(H_ec)),
        "entropy_eo_mean": float(np.mean(H_eo)),
        "cv_accuracy": cv_acc,
        "top_regions": top_regions,
    }