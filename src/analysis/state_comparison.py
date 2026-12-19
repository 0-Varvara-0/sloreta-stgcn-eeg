from __future__ import annotations

import math
import re
from typing import Any

import mne
import numpy as np
from scipy import ndimage, signal, stats

from src.analysis.group_comparison import BAND_SPECS, fdr_bh
from src.analysis.nonlinear import (
    compute_entropy_complexity_plane,
    compute_rosso_wavelet_entropy,
)
from src.viz.i18n import translate_roi_name

STATE_ALGORITHMS: list[dict[str, Any]] = [
    {
        "id": "power",
        "needs_band": True,
        "label_ru": "Спектральная мощность (Welch, дБ)",
        "label_en": "Spectral Power (Welch, dB)",
    },
    {
        "id": "spec_entropy",
        "needs_band": False,
        "label_ru": "Спектральная энтропия Шеннона (Welch)",
        "label_en": "Shannon Spectral Entropy (Welch)",
    },
    {
        "id": "h_ws_morlet",
        "needs_band": False,
        "label_ru": "Вейвлет-энтропия Россо — Morlet (H_WS)",
        "label_en": "Rosso Wavelet Entropy — Morlet (H_WS)",
    },
    {
        "id": "h_ws_dyadic",
        "needs_band": False,
        "label_ru": "Вейвлет-энтропия Россо — Октавные (H_WS)",
        "label_en": "Rosso Wavelet Entropy — Dyadic (H_WS)",
    },
    {
        "id": "h_ws_dwt",
        "needs_band": False,
        "label_ru": "Вейвлет-энтропия Россо — DWT db4 (H_WS)",
        "label_en": "Rosso Wavelet Entropy — DWT db4 (H_WS)",
    },
    {
        "id": "h_pe",
        "needs_band": False,
        "label_ru": "Перестановочная энтропия Bandt–Pompe (H_PE)",
        "label_en": "Permutation Entropy Bandt–Pompe (H_PE)",
    },
    {
        "id": "c_mpr",
        "needs_band": False,
        "label_ru": "Статистическая сложность Россо (C_MPR)",
        "label_en": "Rosso Statistical Complexity (C_MPR)",
    },
]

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


def _extract_algorithm_windows(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]],
    algorithm: str,
    fmin: float,
    fmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    algo = algorithm.lower().strip()
    if algo == "power":
        return _extract_band_features(roi_data, sfreq, intervals, fmin, fmax)
    if algo == "spec_entropy":
        _, H_mat = _extract_band_features(roi_data, sfreq, intervals, fmin, fmax)
        return H_mat, H_mat

    last_mat: np.ndarray | None = None
    for win_sec in (4.0, 2.0):
        if algo == "h_ws_morlet":
            res = compute_rosso_wavelet_entropy(
                roi_data, sfreq, intervals=intervals, method="morlet", win_sec=win_sec, overlap=0.5
            )
            mat = res["windows"].astype(np.float64)
        elif algo == "h_ws_dyadic":
            res = compute_rosso_wavelet_entropy(
                roi_data, sfreq, intervals=intervals, method="dyadic", win_sec=win_sec, overlap=0.5
            )
            mat = res["windows"].astype(np.float64)
        elif algo == "h_ws_dwt":
            res = compute_rosso_wavelet_entropy(
                roi_data, sfreq, intervals=intervals, method="dwt", win_sec=win_sec, overlap=0.5
            )
            mat = res["windows"].astype(np.float64)
        elif algo == "h_pe":
            res = compute_entropy_complexity_plane(
                roi_data, sfreq, intervals=intervals, win_sec=win_sec, overlap=0.5
            )
            mat = res["h_pe_windows"].astype(np.float64)
        elif algo == "c_mpr":
            res = compute_entropy_complexity_plane(
                roi_data, sfreq, intervals=intervals, win_sec=win_sec, overlap=0.5
            )
            mat = res["c_mpr_windows"].astype(np.float64)
        else:
            raise ValueError(f"Неизвестный алгоритм анализа состояний: '{algorithm}'.")

        last_mat = mat
        if mat.shape[0] >= 2:
            return mat, mat

    assert last_mat is not None
    return last_mat, last_mat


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
    algorithm: str = "power",
) -> dict[str, Any]:
    """Сравнивает состояния ЗГ (EC) и ОГ (EO) по 68 зонам sLORETA выбранным алгоритмом (t-test + FDR)."""
    algo = algorithm.lower().strip()
    spec = next((a for a in STATE_ALGORITHMS if a["id"] == algo), STATE_ALGORITHMS[0])
    algo_label = str(spec["label_ru" if lang == "ru" else "label_en"])
    is_power = algo == "power"

    X_ec, H_ec = _extract_algorithm_windows(roi_data, sfreq, ec_intervals, algo, fmin, fmax)
    X_eo, H_eo = _extract_algorithm_windows(roi_data, sfreq, eo_intervals, algo, fmin, fmax)

    if X_ec.shape[0] < 2 or X_eo.shape[0] < 2:
        raise ValueError(
            "Недостаточно данных в интервалах ЗГ или ОГ (нужно минимум 2 окна)."
        )

    t_vals, p_vals = stats.ttest_ind(X_ec, X_eo, axis=0, equal_var=False)
    t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    p_vals = np.nan_to_num(p_vals, nan=1.0, posinf=1.0, neginf=1.0)
    p_fdr = fdr_bh(p_vals)

    mean_ec = np.mean(X_ec, axis=0)
    mean_eo = np.mean(X_eo, axis=0)
    diff_mean = mean_ec - mean_eo

    if is_power:
        suppression_pct = (1.0 - np.power(10.0, -diff_mean / 10.0)) * 100.0
        sig_mask = p_fdr < 0.05
        t_map_3d = np.where(sig_mask & (t_vals > 0), t_vals, 0.0).astype(np.float32)
        if np.max(t_map_3d) <= 1e-6:
            t_map_3d = np.maximum(t_vals, 0.0).astype(np.float32)
        top_order = np.argsort(t_vals)[::-1][:10]
        header_label = f"{algo_label} — {band_label}"
    else:
        suppression_pct = (diff_mean / np.maximum(np.abs(mean_ec), 1e-6)) * 100.0
        sig_mask = p_fdr < 0.05
        t_map_3d = np.where(sig_mask, np.abs(t_vals), 0.0).astype(np.float32)
        if np.max(t_map_3d) <= 1e-6:
            t_map_3d = np.abs(t_vals).astype(np.float32)
        top_order = np.argsort(np.abs(t_vals))[::-1][:10]
        header_label = algo_label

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
        "algorithm": algo,
        "algo_label": algo_label,
        "band_label": header_label,
        "n_windows_ec": int(X_ec.shape[0]),
        "n_windows_eo": int(X_eo.shape[0]),
        "t_values": t_vals,
        "p_values": p_vals,
        "p_fdr": p_fdr,
        "n_significant_fdr": int(np.sum(sig_mask)),
        "t_map_3d": t_map_3d,
        "suppression_pct": suppression_pct,
        "diff_mean": diff_mean,
        "metric_ec_mean": float(np.mean(X_ec)),
        "metric_eo_mean": float(np.mean(X_eo)),
        "entropy_ec_mean": float(np.mean(H_ec)),
        "entropy_eo_mean": float(np.mean(H_eo)),
        "cv_accuracy": cv_acc,
        "top_regions": top_regions,
    }


def compute_rosso_hc_bounds(order: int = 4, n_points: int = 90) -> dict[str, list[float]]:
    """
    Теоретические границы Martin–Plastino–Rosso C_min(H) и C_max(H)
    для плоскости «энтропия — сложность» при порядке перестановок d=order (N=d!).
    """
    n_perm = math.factorial(int(order))
    log_n = math.log(n_perm)
    p_u = np.full(n_perm, 1.0 / float(n_perm), dtype=np.float64)

    pe_star = np.zeros(n_perm, dtype=np.float64)
    pe_star[0] = 1.0
    m_star = 0.5 * (pe_star + p_u)
    s_m_star = -float(np.sum(np.where(m_star > 0.0, m_star * np.log(np.maximum(m_star, 1e-30)), 0.0)))
    q0 = 1.0 / max(s_m_star - 0.5 * log_n, 1e-18)

    def _hc(p: np.ndarray) -> tuple[float, float]:
        mask = p > 0.0
        s_p = -float(np.sum(p[mask] * np.log(p[mask])))
        h_val = s_p / log_n
        m_mix = 0.5 * (p + p_u)
        s_mix = -float(np.sum(m_mix * np.log(np.maximum(m_mix, 1e-30))))
        js = max(0.0, s_mix - 0.5 * s_p - 0.5 * log_n)
        return min(1.0, max(0.0, h_val)), min(1.0, max(0.0, q0 * js * h_val))

    h_min: list[float] = []
    c_min: list[float] = []
    for pv in np.linspace(1.0, 1.0 / float(n_perm), max(20, int(n_points))):
        p = np.full(n_perm, (1.0 - float(pv)) / float(n_perm - 1), dtype=np.float64)
        p[0] = float(pv)
        h_v, c_v = _hc(p)
        h_min.append(h_v)
        c_min.append(c_v)

    h_max: list[float] = []
    c_max: list[float] = []
    per_seg = max(8, int(n_points) // max(1, n_perm - 1))
    for m in range(1, n_perm):
        for pv in np.linspace(0.0, 1.0 / float(m + 1), per_seg):
            p = np.zeros(n_perm, dtype=np.float64)
            p[:m] = (1.0 - float(pv)) / float(m)
            p[m] = float(pv)
            h_v, c_v = _hc(p)
            h_max.append(h_v)
            c_max.append(c_v)

    return {"h_min": h_min, "c_min": c_min, "h_max": h_max, "c_max": c_max}


def _collect_signal_windows(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]] | None,
    win_sec: float = 2.0,
    overlap: float = 0.5,
) -> list[np.ndarray]:
    arr = np.asarray(roi_data, dtype=np.float64)
    n_samples = arr.shape[1]
    use_iv = (
        [(0.0, float(n_samples) / float(sfreq))]
        if not intervals
        else [(float(a), float(b)) for a, b in intervals if float(b) > float(a)]
    )
    win_samples = max(32, int(round(win_sec * sfreq)))
    step_samples = max(8, int(round(win_samples * (1.0 - overlap))))

    windows: list[np.ndarray] = []
    for t0, t1 in use_iv:
        i0 = max(0, int(round(t0 * sfreq)))
        i1 = min(n_samples, int(round(t1 * sfreq)))
        if i1 - i0 < 32:
            continue
        seg = arr[:, i0:i1]
        if seg.shape[1] < win_samples:
            windows.append(seg)
        else:
            for pos in range(0, seg.shape[1] - win_samples + 1, step_samples):
                windows.append(seg[:, pos : pos + win_samples])
    return windows


def analyze_single_recording_algorithm(
    roi_data: np.ndarray,
    sfreq: float,
    roi_names: list[str],
    algorithm: str = "power",
    intervals: list[tuple[float, float]] | None = None,
    fmin: float = 8.0,
    fmax: float = 13.0,
    band_label: str = "Альфа (8–13 Гц)",
    segment_label: str = "Вся запись",
    lang: str = "ru",
) -> dict[str, Any]:
    """
    Самостоятельный расчёт одного из 7 алгоритмов на текущей записи (без обязательного сравнения ЗГ/ОГ).
    Возвращает собственную 3D-карту по 68 зонам, таблицу всех зон, данные профильного графика и пояснение.
    """
    algo = algorithm.lower().strip()
    spec = next((a for a in STATE_ALGORITHMS if a["id"] == algo), STATE_ALGORITHMS[0])
    algo_label = str(spec["label_ru" if lang == "ru" else "label_en"])
    arr = np.asarray(roi_data, dtype=np.float32)
    n_rois = int(arr.shape[0])

    # 1. Спектральная мощность (Welch) по всем 7 ритмам
    if algo == "power":
        windows = _collect_signal_windows(arr, sfreq, intervals, win_sec=2.0, overlap=0.5)
        if not windows:
            raise ValueError("Недостаточно данных в выбранном сегменте для спектрального анализа.")

        n_bands = len(BAND_SPECS)
        band_db_wins = np.zeros((len(windows), n_bands, n_rois), dtype=np.float64)
        band_rel_wins = np.zeros((len(windows), n_bands, n_rois), dtype=np.float64)
        sel_rel_wins = np.zeros((len(windows), n_rois), dtype=np.float64)
        sel_db_wins = np.zeros((len(windows), n_rois), dtype=np.float64)

        for w_idx, w in enumerate(windows):
            nperseg = min(w.shape[1], max(32, int(round(sfreq * 2.0))))
            freqs, psd = signal.welch(w, fs=sfreq, nperseg=nperseg, axis=1)
            broad_mask = (freqs >= 1.0) & (freqs <= min(30.0, sfreq * 0.48))
            total_p = np.sum(psd[:, broad_mask], axis=1) + 1e-24

            for b_i, b in enumerate(BAND_SPECS):
                m = (freqs >= float(b["fmin"])) & (freqs <= float(b["fmax"]))
                if not np.any(m):
                    m[int(np.argmin(np.abs(freqs - 0.5 * (float(b["fmin"]) + float(b["fmax"])))))] = True
                bp_mean = np.mean(psd[:, m], axis=1)
                bp_sum = np.sum(psd[:, m], axis=1)
                band_db_wins[w_idx, b_i] = 10.0 * np.log10(np.maximum(bp_mean, 1e-24))
                band_rel_wins[w_idx, b_i] = 100.0 * bp_sum / total_p

            sm = (freqs >= float(fmin)) & (freqs <= float(fmax))
            if not np.any(sm):
                sm[int(np.argmin(np.abs(freqs - 0.5 * (float(fmin) + float(fmax)))))] = True
            sel_db_wins[w_idx] = 10.0 * np.log10(np.maximum(np.mean(psd[:, sm], axis=1), 1e-24))
            sel_rel_wins[w_idx] = 100.0 * np.sum(psd[:, sm], axis=1) / total_p

        values_mean = np.mean(sel_rel_wins, axis=0)
        values_std = np.std(sel_rel_wins, axis=0, ddof=1 if len(windows) > 1 else 0)
        sel_db_mean = np.mean(sel_db_wins, axis=0)
        band_rel_roi = np.mean(band_rel_wins, axis=0)  # (7, 68)
        band_rel_global = np.mean(band_rel_roi, axis=1)
        band_db_global = np.mean(band_db_wins, axis=(0, 2))
        band_names_loc = [str(b["label_en" if lang == "en" else "label_ru"]).split(" ")[0] for b in BAND_SPECS]
        dom_band_idx = np.argmax(band_rel_roi, axis=0)
        dom_global_idx = int(np.argmax(band_rel_global))

        sel_band_idx = next(
            (i for i, b in enumerate(BAND_SPECS) if abs(float(b["fmin"]) - float(fmin)) < 0.2),
            2,
        )
        map_3d = np.maximum(values_mean, 0.0).astype(np.float32)

        order_idx = np.argsort(values_mean)[::-1]
        rows = []
        for idx in order_idx:
            raw_name = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
            rows.append(
                {
                    "roi_idx": int(idx),
                    "raw_name": raw_name,
                    "loc_name": translate_roi_name(raw_name, lang=lang, include_raw=False),
                    "value": float(values_mean[idx]),
                    "std": float(values_std[idx]),
                    "extra": f"{sel_db_mean[idx]:.1f} дБ | дом.: {band_names_loc[int(dom_band_idx[idx])]}",
                }
            )

        top3 = ", ".join(r["loc_name"] for r in rows[:3])
        summary_html = (
            f"<b>{algo_label} — {band_label}</b> ({segment_label}, окон={len(windows)})<br>"
            f"Средняя относительная доля выбранного ритма по коре: <b>{float(np.mean(values_mean)):.1f}%</b> "
            f"(макс. <b>{float(np.max(values_mean)):.1f}%</b>). "
            f"Преобладающий ритм в целом по записи: <b>{band_names_loc[dom_global_idx]} "
            f"({band_rel_global[dom_global_idx]:.1f}%)</b>.<br>"
            f"Наиболее выраженные зоны выбранного ритма: <i>{top3}</i>."
        )
        return {
            "algorithm": algo,
            "algo_label": f"{algo_label} — {band_label}",
            "segment_label": segment_label,
            "n_windows": len(windows),
            "unit": "%",
            "value_col_title": "Доля ритма (%)" if lang == "ru" else "Band Share (%)",
            "extra_col_title": "Мощность / Дом. ритм" if lang == "ru" else "Power / Dominant",
            "map_3d": map_3d,
            "values_mean": values_mean,
            "values_std": values_std,
            "summary_html": summary_html,
            "rows": rows,
            "chart_type": "bands",
            "chart_data": {
                "labels": band_names_loc,
                "rel_pct": [float(x) for x in band_rel_global],
                "values_db": [float(x) for x in band_db_global],
                "selected_idx": sel_band_idx,
            },
        }

    # 2. Спектральная энтропия Шеннона (1–40 Гц)
    if algo == "spec_entropy":
        windows = _collect_signal_windows(arr, sfreq, intervals, win_sec=2.0, overlap=0.5)
        if not windows:
            raise ValueError("Недостаточно данных в выбранном сегменте для расчёта энтропии.")

        ent_wins = np.zeros((len(windows), n_rois), dtype=np.float64)
        peak_freqs = np.zeros((len(windows), n_rois), dtype=np.float64)
        for w_idx, w in enumerate(windows):
            nperseg = min(w.shape[1], max(32, int(round(sfreq * 2.0))))
            freqs, psd = signal.welch(w, fs=sfreq, nperseg=nperseg, axis=1)
            mask = (freqs >= 1.0) & (freqs <= min(40.0, sfreq * 0.48))
            f_sub = freqs[mask]
            psd_sub = np.maximum(psd[:, mask], 1e-24)
            prob = psd_sub / np.sum(psd_sub, axis=1, keepdims=True)
            ent_wins[w_idx] = -np.sum(prob * np.log(prob + 1e-18), axis=1) / math.log(max(2, prob.shape[1]))
            peak_freqs[w_idx] = f_sub[np.argmax(psd_sub, axis=1)]

        values_mean = np.mean(ent_wins, axis=0)
        values_std = np.std(ent_wins, axis=0, ddof=1 if len(windows) > 1 else 0)
        peak_mean = np.mean(peak_freqs, axis=0)
        map_3d = np.clip(values_mean, 0.0, 1.0).astype(np.float32)

        order_idx = np.argsort(values_mean)[::-1]
        rows = []
        for idx in order_idx:
            raw_name = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
            v = float(values_mean[idx])
            regime = "Широкополосная" if v >= 0.78 else ("Умеренная" if v >= 0.62 else "Ритмичная (пик)")
            rows.append(
                {
                    "roi_idx": int(idx),
                    "raw_name": raw_name,
                    "loc_name": translate_roi_name(raw_name, lang=lang, include_raw=False),
                    "value": v,
                    "std": float(values_std[idx]),
                    "extra": f"пик ~{peak_mean[idx]:.1f} Гц ({regime})",
                }
            )

        summary_html = (
            f"<b>{algo_label}</b> ({segment_label}, окон={len(windows)})<br>"
            f"Средняя спектральная энтропия по коре: <b>{float(np.mean(values_mean)):.3f}</b> "
            f"(диапазон {float(np.min(values_mean)):.3f} – {float(np.max(values_mean)):.3f}).<br>"
            f"Низкие значения указывают на выраженный доминирующий ритм (высокая синхронизация), "
            f"высокие — на распределённый широкополосный/десинхронизированный спектр."
        )
        return {
            "algorithm": algo,
            "algo_label": algo_label,
            "segment_label": segment_label,
            "n_windows": len(windows),
            "unit": "",
            "value_col_title": "H_spec [0..1]",
            "extra_col_title": "Пик / Режим" if lang == "ru" else "Peak / Regime",
            "map_3d": map_3d,
            "values_mean": values_mean,
            "values_std": values_std,
            "summary_html": summary_html,
            "rows": rows,
            "chart_type": "hist",
            "chart_data": {
                "values": [float(x) for x in values_mean],
                "mean": float(np.mean(values_mean)),
                "x_label": "Спектральная энтропия Шеннона H_spec" if lang == "ru" else "Shannon Spectral Entropy",
            },
        }

    # 3–5. Вейвлет-энтропия Россо (Morlet / Dyadic / DWT db4)
    if algo in ("h_ws_morlet", "h_ws_dyadic", "h_ws_dwt"):
        method = algo.replace("h_ws_", "")
        wres = compute_rosso_wavelet_entropy(
            arr, sfreq, intervals=intervals, method=method, win_sec=4.0, overlap=0.5
        )
        values_mean = np.asarray(wres["mean"], dtype=np.float64)
        values_std = np.asarray(wres["std"], dtype=np.float64)
        rel_energy = np.asarray(wres["rel_energy"], dtype=np.float64)  # (68, n_scales)
        scale_labels: list[str] = list(wres["scale_labels"])
        mean_scale_pct = np.mean(rel_energy, axis=0) * 100.0
        dom_scale_roi = np.argmax(rel_energy, axis=1)
        dom_scale_global = int(np.argmax(mean_scale_pct))
        map_3d = np.clip(values_mean, 0.0, 1.0).astype(np.float32)

        order_idx = np.argsort(values_mean)[::-1]
        rows = []
        for idx in order_idx:
            raw_name = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
            s_i = int(dom_scale_roi[idx])
            rows.append(
                {
                    "roi_idx": int(idx),
                    "raw_name": raw_name,
                    "loc_name": translate_roi_name(raw_name, lang=lang, include_raw=False),
                    "value": float(values_mean[idx]),
                    "std": float(values_std[idx]),
                    "extra": f"{scale_labels[s_i]} ({rel_energy[idx, s_i] * 100.0:.1f}%)",
                }
            )

        summary_html = (
            f"<b>{algo_label}</b> ({segment_label}, окон={wres['n_windows']})<br>"
            f"Средняя вейвлет-энтропия Россо H_WS: <b>{float(np.mean(values_mean)):.3f}</b> "
            f"(мин. {float(np.min(values_mean)):.3f}, макс. {float(np.max(values_mean)):.3f}). "
            f"Главный энергонесущий масштаб: <b>{scale_labels[dom_scale_global]} "
            f"({mean_scale_pct[dom_scale_global]:.1f}%)</b>.<br>"
            f"Чем ниже H_WS, тем сильнее энергия сосредоточена в одном частотно-временном масштабе; "
            f"высокая H_WS отражает мультичастотную активность."
        )
        return {
            "algorithm": algo,
            "algo_label": algo_label,
            "segment_label": segment_label,
            "n_windows": int(wres["n_windows"]),
            "unit": "",
            "value_col_title": "H_WS [0..1]",
            "extra_col_title": "Главный масштаб" if lang == "ru" else "Dominant Scale",
            "map_3d": map_3d,
            "values_mean": values_mean,
            "values_std": values_std,
            "summary_html": summary_html,
            "rows": rows,
            "chart_type": "scales",
            "chart_data": {
                "labels": scale_labels,
                "rel_pct": [float(x) for x in mean_scale_pct],
                "dominant_idx": dom_scale_global,
            },
        }

    # 6–7. Плоскость Россо «Энтропия — Сложность» (H_PE и C_MPR)
    if algo in ("h_pe", "c_mpr"):
        pres = compute_entropy_complexity_plane(
            arr, sfreq, intervals=intervals, order=4, delay=2, win_sec=4.0, overlap=0.5
        )
        h_mean = np.asarray(pres["h_pe_mean"], dtype=np.float64)
        h_std = np.asarray(pres["h_pe_std"], dtype=np.float64)
        c_mean = np.asarray(pres["c_mpr_mean"], dtype=np.float64)
        c_std = np.asarray(pres["c_mpr_std"], dtype=np.float64)

        is_c = algo == "c_mpr"
        values_mean = c_mean if is_c else h_mean
        values_std = c_std if is_c else h_std
        map_3d = np.clip(values_mean, 0.0, 1.0).astype(np.float32)
        bounds = compute_rosso_hc_bounds(order=int(pres["order"]), n_points=100)

        order_idx = np.argsort(values_mean)[::-1]
        rows = []
        roi_loc_all = [
            translate_roi_name(roi_names[i] if i < len(roi_names) else f"ROI {i + 1}", lang=lang, include_raw=False)
            for i in range(n_rois)
        ]
        hemispheres = [
            "lh" if (i < len(roi_names) and roi_names[i].endswith("-lh")) else "rh"
            for i in range(n_rois)
        ]
        for idx in order_idx:
            raw_name = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
            extra_val = f"H_PE = {h_mean[idx]:.3f}" if is_c else f"C_MPR = {c_mean[idx]:.3f}"
            rows.append(
                {
                    "roi_idx": int(idx),
                    "raw_name": raw_name,
                    "loc_name": roi_loc_all[idx],
                    "value": float(values_mean[idx]),
                    "std": float(values_std[idx]),
                    "extra": extra_val,
                }
            )

        summary_html = (
            f"<b>{algo_label}</b> ({segment_label}, d={pres['order']}, τ={pres['delay']}, окон={pres['n_windows']})<br>"
            f"Центр облака 68 зон на плоскости Россо: <b>H_PE = {float(np.mean(h_mean)):.3f}</b>, "
            f"<b>C_MPR = {float(np.mean(c_mean)):.3f}</b>.<br>"
            f"На диаграмме ниже каждая точка — корковая зона между теоретическими границами C_min и C_max: "
            f"левее — более регулярная ритмика, правее — стохастическая динамика, "
            f"выше по C_MPR — богатая структурированная нейродинамика."
        )
        return {
            "algorithm": algo,
            "algo_label": algo_label,
            "segment_label": segment_label,
            "n_windows": int(pres["n_windows"]),
            "unit": "",
            "value_col_title": "C_MPR [0..1]" if is_c else "H_PE [0..1]",
            "extra_col_title": "Парная метрика (H_PE)" if is_c else "Парная метрика (C_MPR)",
            "map_3d": map_3d,
            "values_mean": values_mean,
            "values_std": values_std,
            "summary_html": summary_html,
            "rows": rows,
            "chart_type": "hc_plane",
            "chart_data": {
                "h_pe": [float(x) for x in h_mean],
                "c_mpr": [float(x) for x in c_mean],
                "roi_labels": roi_loc_all,
                "hemispheres": hemispheres,
                "bounds": bounds,
            },
        }

    raise ValueError(f"Неизвестный алгоритм анализа: '{algorithm}'.")