from __future__ import annotations

import json
from pathlib import Path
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


def compute_subject_state_band_power(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]],
    bands: list[dict[str, Any]] = BAND_SPECS,
    win_sec: float = 2.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, int]:
    """
    Вычисляет среднюю по окнам лог-мощность (дБ) для одного испытуемого и одного состояния.
    Возвращает:
      band_means_db: shape (n_bands, n_rois)
      n_windows: число обработанных окон
    """
    n_rois, n_samples = roi_data.shape
    n_bands = len(bands)
    win_samples = max(16, int(round(win_sec * sfreq)))
    step_samples = max(4, int(round(win_samples * (1.0 - overlap))))
    nperseg = min(win_samples, max(32, int(round(sfreq * 2.0))))

    window_slices: list[np.ndarray] = []
    for t0, t1 in intervals:
        i0 = max(0, int(round(t0 * sfreq)))
        i1 = min(n_samples, int(round(t1 * sfreq)))
        if i1 - i0 < 16:
            continue
        seg = roi_data[:, i0:i1]
        if seg.shape[1] < win_samples:
            window_slices.append(seg)
        else:
            for pos in range(0, seg.shape[1] - win_samples + 1, step_samples):
                window_slices.append(seg[:, pos : pos + win_samples])

    if not window_slices:
        raise ValueError("Недостаточно данных в интервалах состояния (0 окон).")

    freqs_ref: np.ndarray | None = None
    band_masks: list[np.ndarray] = []
    sum_db = np.zeros((n_bands, n_rois), dtype=np.float64)

    for w in window_slices:
        cur_nperseg = min(w.shape[1], nperseg)
        freqs, psd = signal.welch(w, fs=sfreq, nperseg=cur_nperseg, axis=1)
        if freqs_ref is None or freqs.shape != freqs_ref.shape or not np.allclose(freqs, freqs_ref):
            freqs_ref = freqs
            band_masks = []
            for b in bands:
                mask = (freqs >= float(b["fmin"])) & (freqs <= float(b["fmax"]))
                if not np.any(mask):
                    nearest = int(np.argmin(np.abs(freqs - 0.5 * (float(b["fmin"]) + float(b["fmax"])))))
                    mask[nearest] = True
                band_masks.append(mask)

        for b_idx, mask in enumerate(band_masks):
            bp = np.mean(psd[:, mask], axis=1)
            sum_db[b_idx] += 10.0 * np.log10(np.maximum(bp, 1e-24))

    n_win = len(window_slices)
    return sum_db / float(n_win), n_win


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


def _paired_wilcoxon_matrix(diffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """diffs shape: (n_subjects, n_rois). Возвращает (w_stat, p_val)."""
    n_rois = diffs.shape[1]
    w_vals = np.zeros(n_rois, dtype=np.float64)
    p_vals = np.ones(n_rois, dtype=np.float64)
    for r in range(n_rois):
        d = diffs[:, r]
        if np.allclose(d, 0.0) or not np.all(np.isfinite(d)):
            continue
        try:
            res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            w_vals[r] = float(res.statistic)
            p_vals[r] = float(res.pvalue)
        except ValueError:
            pass
    return w_vals, p_vals


def run_group_ec_eo_comparison(
    manifest_path: str | Path,
    condition: str = "fon",
    project_root: str | Path | None = None,
    max_block_sec: float | None = None,
    win_sec: float = 2.0,
    overlap: float = 0.5,
    lang: str = "ru",
) -> dict[str, Any]:
    """
    Парное групповое сравнение ЗГ (EC, S 1) vs ОГ (EO, S 2) по всем испытуемым условия.
    На каждого испытуемого берётся ОДНО среднее значение в ЗГ и ОДНО в ОГ (без псевдорепликации).
    """
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.exists():
        raise FileNotFoundError(f"Манифест не найден: {manifest_file}")

    root = manifest_file.parent.parent.parent if project_root is None else Path(project_root).resolve()

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    roi_names: list[str] = list(manifest.get("roi_names", []))
    items: dict[str, Any] = manifest.get("items", {})
    selected_items = [
        (key, meta)
        for key, meta in sorted(items.items())
        if str(meta.get("condition", "")).lower() == condition.lower()
    ]
    if not selected_items:
        raise ValueError(f"В манифесте нет записей для условия '{condition}'.")

    ec_tensors: list[np.ndarray] = []
    eo_tensors: list[np.ndarray] = []
    subjects_info: list[dict[str, Any]] = []
    n_bands = len(BAND_SPECS)

    for item_key, meta in selected_items:
        npy_rel = Path(meta["npy_file"])
        npy_path = npy_rel if npy_rel.is_absolute() else (root / npy_rel)
        if not npy_path.exists():
            raise FileNotFoundError(f"Не найден файл матрицы: {npy_path}")

        roi_data = np.asarray(np.load(npy_path), dtype=np.float32)
        if roi_data.ndim != 2:
            raise ValueError(f"{item_key}: ожидалась 2D-матрица (68, T), получено {roi_data.shape}")
        if not roi_names:
            roi_names = [f"ROI_{i + 1}" for i in range(roi_data.shape[0])]

        sfreq = float(meta["sfreq"])
        ec_ints = _trim_intervals(meta.get("ec_intervals", []), max_block_sec)
        eo_ints = _trim_intervals(meta.get("eo_intervals", []), max_block_sec)

        qc = inspect_roi_qc(roi_data)
        if qc["n_nan"] > 0 or qc["n_inf"] > 0:
            raise ValueError(f"{item_key}: обнаружены NaN ({qc['n_nan']}) или Inf ({qc['n_inf']})!")

        ec_means, n_win_ec = compute_subject_state_band_power(
            roi_data, sfreq, ec_ints, bands=BAND_SPECS, win_sec=win_sec, overlap=overlap
        )
        eo_means, n_win_eo = compute_subject_state_band_power(
            roi_data, sfreq, eo_ints, bands=BAND_SPECS, win_sec=win_sec, overlap=overlap
        )

        ec_tensors.append(ec_means)
        eo_tensors.append(eo_means)
        subjects_info.append(
            {
                "subject_id": str(meta["subject_id"]),
                "item_key": item_key,
                "npy_file": str(meta["npy_file"]),
                "sfreq": sfreq,
                "duration_sec": float(meta.get("duration_sec", roi_data.shape[1] / sfreq)),
                "n_win_ec": n_win_ec,
                "n_win_eo": n_win_eo,
                "ec_sec": round(sum(t1 - t0 for t0, t1 in ec_ints), 2),
                "eo_sec": round(sum(t1 - t0 for t0, t1 in eo_ints), 2),
                "ica_excluded": len(meta.get("preprocess", {}).get("excluded_components", [])),
                "warnings": list(meta.get("warnings", [])),
                "qc": qc,
            }
        )

    p99_all = np.array([s["qc"]["p99_abs"] for s in subjects_info], dtype=np.float64)
    p99_med = float(np.median(p99_all)) if len(p99_all) > 0 else 0.0
    for s in subjects_info:
        ratio = (s["qc"]["p99_abs"] / p99_med) if p99_med > 1e-30 else 1.0
        s["qc"]["scale_ratio_vs_median"] = round(ratio, 3)
        s["qc"]["is_scale_outlier"] = bool(ratio > 5.0 or ratio < 0.2)

    X_ec = np.stack(ec_tensors, axis=0)  # (N, 7, 68)
    X_eo = np.stack(eo_tensors, axis=0)
    n_subj, _, n_rois = X_ec.shape

    if n_subj < 2:
        raise ValueError(f"Для парного группового теста нужно минимум 2 испытуемых (найдено: {n_subj}).")

    p_ttest_mat = np.ones((n_bands, n_rois), dtype=np.float64)
    p_wilcox_mat = np.ones((n_bands, n_rois), dtype=np.float64)
    band_raw: list[dict[str, Any]] = []

    for b_idx, b_spec in enumerate(BAND_SPECS):
        ec_b = X_ec[:, b_idx, :]
        eo_b = X_eo[:, b_idx, :]
        diffs = ec_b - eo_b

        t_vals, p_t = stats.ttest_rel(ec_b, eo_b, axis=0)
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        p_t = np.nan_to_num(p_t, nan=1.0, posinf=1.0, neginf=1.0)
        q_t = fdr_bh(p_t)

        w_vals, p_w = _paired_wilcoxon_matrix(diffs)
        q_w = fdr_bh(p_w)

        p_ttest_mat[b_idx] = p_t
        p_wilcox_mat[b_idx] = p_w

        mean_ec = np.mean(ec_b, axis=0)
        mean_eo = np.mean(eo_b, axis=0)
        mean_diff = np.mean(diffs, axis=0)
        sd_diff = np.std(diffs, axis=0, ddof=1)
        cohens_dz = np.divide(
            mean_diff, sd_diff, out=np.zeros_like(mean_diff), where=sd_diff > 1e-12
        )
        suppression_pct = (1.0 - np.power(10.0, -mean_diff / 10.0)) * 100.0
        n_ec_gt_eo = np.sum(diffs > 0.0, axis=0).astype(int)

        band_raw.append(
            {
                "b_idx": b_idx,
                "spec": b_spec,
                "t_vals": t_vals,
                "p_t": p_t,
                "q_t": q_t,
                "w_vals": w_vals,
                "p_w": p_w,
                "q_w": q_w,
                "mean_ec_db": mean_ec,
                "mean_eo_db": mean_eo,
                "mean_diff_db": mean_diff,
                "cohens_dz": cohens_dz,
                "suppression_pct": suppression_pct,
                "n_ec_gt_eo": n_ec_gt_eo,
            }
        )

    q_t_global = fdr_bh(p_ttest_mat)
    q_w_global = fdr_bh(p_wilcox_mat)

    bands_result: dict[str, Any] = {}
    for entry in band_raw:
        b_idx = entry["b_idx"]
        b_spec = entry["spec"]
        bid = str(b_spec["id"])
        q_tg = q_t_global[b_idx]
        q_wg = q_w_global[b_idx]

        rows = []
        for r_idx in range(n_rois):
            raw_name = roi_names[r_idx]
            rows.append(
                {
                    "roi_idx": r_idx,
                    "raw_name": raw_name,
                    "loc_name": translate_roi_name(raw_name, lang=lang, include_raw=False),
                    "mean_ec_db": float(entry["mean_ec_db"][r_idx]),
                    "mean_eo_db": float(entry["mean_eo_db"][r_idx]),
                    "diff_db": float(entry["mean_diff_db"][r_idx]),
                    "suppression_pct": float(entry["suppression_pct"][r_idx]),
                    "cohens_dz": float(entry["cohens_dz"][r_idx]),
                    "n_ec_gt_eo": int(entry["n_ec_gt_eo"][r_idx]),
                    "t_stat": float(entry["t_vals"][r_idx]),
                    "p_ttest": float(entry["p_t"][r_idx]),
                    "q_ttest": float(entry["q_t"][r_idx]),
                    "q_ttest_global": float(q_tg[r_idx]),
                    "w_stat": float(entry["w_vals"][r_idx]),
                    "p_wilcoxon": float(entry["p_w"][r_idx]),
                    "q_wilcoxon": float(entry["q_w"][r_idx]),
                    "q_wilcoxon_global": float(q_wg[r_idx]),
                }
            )

        sig_t = entry["q_t"] < 0.05
        t_map_3d = np.where(sig_t & (entry["t_vals"] > 0), entry["t_vals"], 0.0).astype(np.float32)

        bands_result[bid] = {
            "id": bid,
            "fmin": float(b_spec["fmin"]),
            "fmax": float(b_spec["fmax"]),
            "label_ru": str(b_spec["label_ru"]),
            "label_en": str(b_spec["label_en"]),
            "n_sig_ttest_fdr": int(np.sum(entry["q_t"] < 0.05)),
            "n_sig_ttest_global_fdr": int(np.sum(q_tg < 0.05)),
            "n_sig_wilcoxon_fdr": int(np.sum(entry["q_w"] < 0.05)),
            "n_sig_wilcoxon_global_fdr": int(np.sum(q_wg < 0.05)),
            "n_sig_ttest_uncorr": int(np.sum(entry["p_t"] < 0.05)),
            "n_sig_wilcoxon_uncorr": int(np.sum(entry["p_w"] < 0.05)),
            "t_map_3d_pos": t_map_3d.tolist(),
            "rois": rows,
        }

    return {
        "condition": condition,
        "n_subjects": n_subj,
        "n_rois": n_rois,
        "params": {
            "win_sec": win_sec,
            "overlap": overlap,
            "max_block_sec": max_block_sec,
        },
        "roi_names": roi_names,
        "subjects": subjects_info,
        "subject_ec_db": X_ec.tolist(),
        "subject_eo_db": X_eo.tolist(),
        "bands": bands_result,
    }