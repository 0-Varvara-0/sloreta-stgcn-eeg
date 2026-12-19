from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal, stats

from src.viz.i18n import translate_roi_name

BAND_SPECS: list[dict[str, Any]] = [
    {"id": "delta", "fmin": 1.0, "fmax": 4.0, "label_ru": "Дельта (1–4 Гц)", "label_en": "Delta (1–4 Hz)"},
    {"id": "theta", "fmin": 4.0, "fmax": 8.0, "label_ru": "Тета (4–8 Гц)", "label_en": "Theta (4–8 Hz)"},
    {"id": "alpha", "fmin": 8.0, "fmax": 13.0, "label_ru": "Альфа (8–13 Гц)", "label_en": "Alpha (8–13 Hz)"},
    {"id": "beta1", "fmin": 13.0, "fmax": 17.0, "label_ru": "Бета-1 (13–17 Гц)", "label_en": "Beta-1 (13–17 Hz)"},
    {"id": "beta2", "fmin": 17.0, "fmax": 21.0, "label_ru": "Бета-2 (17–21 Гц)", "label_en": "Beta-2 (17–21 Hz)"},
    {"id": "beta3", "fmin": 21.0, "fmax": 25.0, "label_ru": "Бета-3 (21–25 Гц)", "label_en": "Beta-3 (21–25 Hz)"},
    {"id": "beta4", "fmin": 25.0, "fmax": 29.0, "label_ru": "Бета-4 (25–29 Гц)", "label_en": "Beta-4 (25–29 Hz)"},
]


def fdr_bh(p_vals: np.ndarray) -> np.ndarray:
    """Поправка Бенджамини — Хохберга (FDR) на множественные сравнения."""
    p = np.asarray(p_vals, dtype=np.float64)
    shape = p.shape
    flat = p.ravel()
    n = flat.size
    if n == 0:
        return p.copy()
    flat = np.nan_to_num(flat, nan=1.0, posinf=1.0, neginf=1.0)
    order = np.argsort(flat)
    ranked = flat[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out.reshape(shape)


def _trim_intervals(
    intervals: list[list[float]] | list[tuple[float, float]],
    max_block_sec: float | None,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for seg in intervals:
        t0, t1 = float(seg[0]), float(seg[1])
        if max_block_sec is not None and max_block_sec > 0 and (t1 - t0) > max_block_sec:
            t1 = t0 + float(max_block_sec)
        if t1 > t0:
            out.append((t0, t1))
    return out


def inspect_roi_qc(roi_data: np.ndarray) -> dict[str, Any]:
    """Базовая проверка качества сырой матрицы sLORETA (68, T)."""
    n_nan = int(np.isnan(roi_data).sum())
    n_inf = int(np.isinf(roi_data).sum())
    finite = roi_data[np.isfinite(roi_data)]
    if finite.size == 0:
        return {
            "n_nan": n_nan,
            "n_inf": n_inf,
            "rms": 0.0,
            "median_abs": 0.0,
            "p99_abs": 0.0,
            "max_abs": 0.0,
            "frac_negative": 0.0,
        }
    abs_f = np.abs(finite)
    return {
        "n_nan": n_nan,
        "n_inf": n_inf,
        "rms": float(np.sqrt(np.mean(finite.astype(np.float64) ** 2))),
        "median_abs": float(np.median(abs_f)),
        "p99_abs": float(np.percentile(abs_f, 99.0)),
        "max_abs": float(np.max(abs_f)),
        "frac_negative": float(np.mean(finite < 0.0)),
    }


def _recording_band_mean_db(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]],
    fmin: float,
    fmax: float,
    t_offset: float = 0.0,
    win_sec: float = 2.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, float, int]:
    """Средняя мощность (дБ) по 68 зонам и средняя спектральная энтропия по заданным интервалам."""
    arr = np.asarray(roi_data, dtype=np.float64)
    n_rois, n_samples = arr.shape
    win_samples = max(16, int(round(win_sec * sfreq)))
    step_samples = max(4, int(round(win_samples * (1.0 - overlap))))

    power_rows: list[np.ndarray] = []
    ent_vals: list[float] = []

    for start_sec, end_sec in intervals:
        i0 = max(0, int(round((float(start_sec) - t_offset) * sfreq)))
        i1 = min(n_samples, int(round((float(end_sec) - t_offset) * sfreq)))
        if i1 - i0 < 16:
            continue

        seg = arr[:, i0:i1]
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
                band_mask[int(np.argmin(np.abs(freqs - 0.5 * (fmin + fmax))))] = True
            bp = np.mean(psd[:, band_mask], axis=1)
            power_rows.append(10.0 * np.log10(np.maximum(bp, 1e-24)))

            spec_mask = (freqs >= 1.0) & (freqs <= min(40.0, sfreq * 0.48))
            psd_sub = np.maximum(psd[:, spec_mask], 1e-24)
            prob = psd_sub / np.sum(psd_sub, axis=1, keepdims=True)
            n_bins = max(2, prob.shape[1])
            ent = -np.sum(prob * np.log(prob + 1e-18), axis=1) / math.log(n_bins)
            ent_vals.append(float(np.mean(ent)))

    if not power_rows:
        return np.full(n_rois, np.nan, dtype=np.float64), float("nan"), 0

    mat = np.vstack(power_rows)
    return np.mean(mat, axis=0), float(np.mean(ent_vals)), int(mat.shape[0])


def compare_group_ec_eo(
    records: list[dict[str, Any]],
    roi_names: list[str],
    fmin: float = 8.0,
    fmax: float = 13.0,
    band_label: str = "Альфа (8–13 Гц)",
    lang: str = "ru",
) -> dict[str, Any]:
    """
    Групповое парное сравнение состояний ЗГ (EC) и ОГ (EO) по выбранным записям сессии.
    Каждая запись даёт пару векторов (68,) для ЗГ и ОГ; по выборке из N записей
    выполняется парный t-тест с поправкой Бенджамини — Хохберга (FDR < 0.05) и Cohen's d_z.
    """
    if len(records) < 2:
        raise ValueError("Для группового сравнения выберите минимум 2 записи с рассчитанной sLORETA.")

    ec_rows: list[np.ndarray] = []
    eo_rows: list[np.ndarray] = []
    per_recording: list[dict[str, Any]] = []
    ent_ec_list: list[float] = []
    ent_eo_list: list[float] = []
    skipped: list[str] = []

    for rec in records:
        name = str(rec["name"])
        roi_data = np.asarray(rec["roi_data"], dtype=np.float32)
        sfreq = float(rec["sfreq"])
        t_offset = float(rec.get("t_offset", 0.0))
        ec_iv = list(rec.get("ec_intervals", []))
        eo_iv = list(rec.get("eo_intervals", []))

        if not ec_iv or not eo_iv:
            skipped.append(f"{name} (нет интервалов ЗГ/ОГ)")
            continue

        mean_ec, ent_ec, n_w_ec = _recording_band_mean_db(
            roi_data, sfreq, ec_iv, fmin, fmax, t_offset=t_offset
        )
        mean_eo, ent_eo, n_w_eo = _recording_band_mean_db(
            roi_data, sfreq, eo_iv, fmin, fmax, t_offset=t_offset
        )
        if n_w_ec < 1 or n_w_eo < 1 or np.any(~np.isfinite(mean_ec)) or np.any(~np.isfinite(mean_eo)):
            skipped.append(f"{name} (слишком короткие интервалы ЗГ/ОГ)")
            continue

        ec_rows.append(mean_ec)
        eo_rows.append(mean_eo)
        ent_ec_list.append(ent_ec)
        ent_eo_list.append(ent_eo)

        diff_r = mean_ec - mean_eo
        mean_diff_r = float(np.mean(diff_r))
        supp_r = float((1.0 - (10.0 ** (-mean_diff_r / 10.0))) * 100.0)
        ec_sec = float(sum(float(b) - float(a) for a, b in ec_iv))
        eo_sec = float(sum(float(b) - float(a) for a, b in eo_iv))
        per_recording.append(
            {
                "name": name,
                "ec_sec": ec_sec,
                "eo_sec": eo_sec,
                "n_win_ec": n_w_ec,
                "n_win_eo": n_w_eo,
                "mean_ec_db": float(np.mean(mean_ec)),
                "mean_eo_db": float(np.mean(mean_eo)),
                "mean_diff_db": mean_diff_r,
                "suppression_pct": supp_r,
                "n_rois_ec_gt_eo": int(np.sum(diff_r > 0.0)),
            }
        )

    n_valid = len(ec_rows)
    if n_valid < 2:
        reason = f" Пропущены: {', '.join(skipped)}." if skipped else ""
        raise ValueError(
            f"Недостаточно валидных записей с ЗГ и ОГ для группового сравнения (получено {n_valid}, нужно ≥ 2).{reason}"
        )

    X_ec = np.vstack(ec_rows)  # (N, 68)
    X_eo = np.vstack(eo_rows)  # (N, 68)
    diff = X_ec - X_eo  # (N, 68)

    t_vals, p_vals = stats.ttest_rel(X_ec, X_eo, axis=0)
    t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    p_vals = np.nan_to_num(p_vals, nan=1.0, posinf=1.0, neginf=1.0)
    p_fdr = fdr_bh(p_vals)

    mean_diff = np.mean(diff, axis=0)
    sd_diff = np.std(diff, axis=0, ddof=1)
    cohens_dz = np.where(sd_diff > 1e-12, mean_diff / np.maximum(sd_diff, 1e-12), 0.0)
    suppression_pct = (1.0 - np.power(10.0, -mean_diff / 10.0)) * 100.0

    sig_mask = p_fdr < 0.05
    t_map_3d = np.where(sig_mask & (t_vals > 0), t_vals, 0.0).astype(np.float32)
    if float(np.max(t_map_3d)) <= 1e-6:
        t_map_3d = np.maximum(t_vals, 0.0).astype(np.float32)

    order = np.argsort(t_vals)[::-1]
    roi_rows: list[dict[str, Any]] = []
    for idx in order:
        raw_name = roi_names[idx] if idx < len(roi_names) else f"ROI {idx + 1}"
        roi_rows.append(
            {
                "roi_idx": int(idx),
                "raw_name": raw_name,
                "loc_name": translate_roi_name(raw_name, lang=lang, include_raw=False),
                "t_stat": float(t_vals[idx]),
                "p_val": float(p_vals[idx]),
                "p_fdr": float(p_fdr[idx]),
                "cohens_dz": float(cohens_dz[idx]),
                "diff_db": float(mean_diff[idx]),
                "suppression_pct": float(suppression_pct[idx]),
                "n_pos_subjects": int(np.sum(diff[:, idx] > 0.0)),
            }
        )

    return {
        "band_label": band_label,
        "fmin": float(fmin),
        "fmax": float(fmax),
        "n_recordings": n_valid,
        "skipped": skipped,
        "t_values": t_vals,
        "p_values": p_vals,
        "p_fdr": p_fdr,
        "cohens_dz": cohens_dz,
        "mean_diff_db": mean_diff,
        "suppression_pct": suppression_pct,
        "n_significant_fdr": int(np.sum(sig_mask)),
        "t_map_3d": t_map_3d,
        "mean_suppression_global": float(np.mean([r["suppression_pct"] for r in per_recording])),
        "mean_dz_global": float(np.mean(cohens_dz)),
        "entropy_ec_mean": float(np.mean(ent_ec_list)),
        "entropy_eo_mean": float(np.mean(ent_eo_list)),
        "roi_rows": roi_rows,
        "per_recording": per_recording,
    }