from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from src.analysis.deconfounding import (
    add_within_subject_covariates,
    build_technical_covariates,
    compute_icc_3_1,
    fit_condition_mixed_effects,
)
from src.analysis.group_comparison import (
    BAND_SPECS,
    _trim_intervals,
    fdr_bh,
    inspect_roi_qc,
)
from src.viz.i18n import translate_roi_name

MEASURES: tuple[str, ...] = ("dwpli", "imcoh")
MEASURE_LABELS_RU: dict[str, str] = {
    "dwpli": "dwPLI (debiased WPLI²)",
    "imcoh": "|imCoh| (мнимая когерентность)",
}

GLOBAL_METRIC_SPECS: list[dict[str, str]] = [
    {"id": "mean_conn", "label_ru": "Средняя связность (все 2278 рёбер)"},
    {"id": "global_efficiency", "label_ru": "Глобальная эффективность (top-20%)"},
    {"id": "mean_clustering", "label_ru": "Средняя кластеризация (Onnela, top-20%)"},
    {"id": "interhemi_diff", "label_ru": "Межполушарное минус внутриполушарное"},
]

_BOUNDARY_RE = re.compile(r"boundary[^:]*:\s*\[([^\]]*)\]", re.IGNORECASE)


def parse_boundary_times(warnings: list[str] | None) -> list[float]:
    """Извлекает моменты boundary (сек) из списка warnings в manifest.json."""
    out: list[float] = []
    for w in warnings or []:
        m = _BOUNDARY_RE.search(str(w))
        if not m:
            continue
        for tok in m.group(1).split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                val = float(tok)
                if math.isfinite(val):
                    out.append(val)
            except ValueError:
                continue
    return sorted(set(out))


def extract_clean_windows(
    n_samples: int,
    sfreq: float,
    intervals: list[tuple[float, float]],
    win_sec: float = 4.0,
    overlap: float = 0.5,
    boundary_times: list[float] | None = None,
    boundary_pad_sec: float = 0.5,
) -> tuple[list[tuple[int, int]], int]:
    """
    Возвращает список чистых окон (start_idx, stop_idx) строго внутри переданных
    интервалов состояния, отбрасывая окна, касающиеся [boundary - pad, boundary + pad].
    """
    if win_sec <= 0.0:
        raise ValueError(f"win_sec должен быть > 0, получено {win_sec}.")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap должен быть в [0, 1), получено {overlap}.")

    win_samples = max(16, int(round(float(win_sec) * float(sfreq))))
    step_samples = max(4, int(round(win_samples * (1.0 - float(overlap)))))
    bounds = boundary_times or []
    pad = max(0.0, float(boundary_pad_sec))

    windows: list[tuple[int, int]] = []
    n_dropped = 0
    for t0_seg, t1_seg in intervals:
        i0 = max(0, int(round(float(t0_seg) * float(sfreq))))
        i1 = min(int(n_samples), int(round(float(t1_seg) * float(sfreq))))
        if i1 - i0 < win_samples:
            continue
        for pos in range(i0, i1 - win_samples + 1, step_samples):
            stop = pos + win_samples
            w_t0 = pos / float(sfreq)
            w_t1 = stop / float(sfreq)
            if bounds and any((w_t0 - pad) <= bt <= (w_t1 + pad) for bt in bounds):
                n_dropped += 1
                continue
            windows.append((pos, stop))

    return windows, n_dropped


def compute_state_connectivity(
    roi_data: np.ndarray,
    sfreq: float,
    windows: list[tuple[int, int]],
    bands: list[dict[str, Any]] = BAND_SPECS,
    scale_rms: float | None = None,
) -> dict[str, np.ndarray]:
    """
    Считает статические матрицы связности dwPLI (unclipped) и |imCoh|
    размером (n_bands, n_roi, n_roi) через окно Ханна и аккумуляторы по бинам rfft.
    """
    if len(windows) < 2:
        raise ValueError(f"Для оценки dwPLI нужно минимум 2 окна (сейчас: {len(windows)}).")

    n_roi = int(roi_data.shape[0])
    win_samples = int(windows[0][1] - windows[0][0])
    n_bands = len(bands)

    freqs = np.fft.rfftfreq(win_samples, d=1.0 / float(sfreq))
    min_f = min(float(b["fmin"]) for b in bands)
    max_f = max(float(b["fmax"]) for b in bands)
    f_all_mask = (freqs >= min_f) & (freqs <= max_f)
    if not np.any(f_all_mask):
        raise ValueError(f"В сетке частот нет бинов в диапазоне [{min_f}, {max_f}] Гц.")

    freqs_sel = freqs[f_all_mask]
    n_f = int(freqs_sel.size)

    band_masks: list[np.ndarray] = []
    for b in bands:
        bm = (freqs_sel >= float(b["fmin"])) & (freqs_sel <= float(b["fmax"]))
        if not np.any(bm):
            nearest = int(np.argmin(np.abs(freqs_sel - 0.5 * (float(b["fmin"]) + float(b["fmax"])))))
            bm[nearest] = True
        band_masks.append(bm)

    hann = np.hanning(win_samples).astype(np.float64)
    if scale_rms is None or not math.isfinite(scale_rms) or scale_rms <= 1e-12:
        scale = max(float(np.sqrt(np.mean(roi_data[:, windows[0][0] : windows[0][1]].astype(np.float64) ** 2))), 1e-12)
    else:
        scale = float(scale_rms)
    inv_scale = 1.0 / scale

    sum_im = np.zeros((n_f, n_roi, n_roi), dtype=np.float64)
    sum_abs_im = np.zeros((n_f, n_roi, n_roi), dtype=np.float64)
    sum_im2 = np.zeros((n_f, n_roi, n_roi), dtype=np.float64)
    sum_psd = np.zeros((n_f, n_roi), dtype=np.float64)

    for i0, i1 in windows:
        seg = roi_data[:, i0:i1].astype(np.float64, copy=False) * inv_scale
        seg = (seg - np.mean(seg, axis=1, keepdims=True)) * hann
        spec = np.fft.rfft(seg, axis=1)[:, f_all_mask]  # (n_roi, n_f)
        fr = spec.real.T  # (n_f, n_roi)
        fi = spec.imag.T  # (n_f, n_roi)
        sum_psd += fr * fr + fi * fi
        im = fi[:, :, None] * fr[:, None, :] - fr[:, :, None] * fi[:, None, :]
        sum_im += im
        sum_abs_im += np.abs(im)
        sum_im2 += im * im

    # Vinck et al. (2011): dwPLI^2 (без клиппинга отрицательных значений)
    num_dw = sum_im * sum_im - sum_im2
    den_dw = sum_abs_im * sum_abs_im - sum_im2
    dwpli_f = np.divide(num_dw, den_dw, out=np.zeros_like(num_dw), where=den_dw > 1e-30)
    dwpli_f = np.clip(dwpli_f, -1.0, 1.0)

    # Nolte et al. (2004): |imCoh|
    den_ic = np.sqrt(sum_psd[:, :, None] * sum_psd[:, None, :])
    imcoh_f = np.divide(np.abs(sum_im), den_ic, out=np.zeros_like(sum_im), where=den_ic > 1e-30)
    imcoh_f = np.clip(imcoh_f, 0.0, 1.0)

    dwpli_out = np.zeros((n_bands, n_roi, n_roi), dtype=np.float32)
    imcoh_out = np.zeros((n_bands, n_roi, n_roi), dtype=np.float32)
    for b_idx, bm in enumerate(band_masks):
        m_dw = np.mean(dwpli_f[bm], axis=0)
        m_dw = 0.5 * (m_dw + m_dw.T)
        np.fill_diagonal(m_dw, 0.0)
        dwpli_out[b_idx] = m_dw.astype(np.float32)

        m_ic = np.mean(imcoh_f[bm], axis=0)
        m_ic = 0.5 * (m_ic + m_ic.T)
        np.fill_diagonal(m_ic, 0.0)
        imcoh_out[b_idx] = m_ic.astype(np.float32)

    return {"dwpli": dwpli_out, "imcoh": imcoh_out}


def compute_graph_metrics(
    mat: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    inter_mask: np.ndarray,
    intra_mask: np.ndarray,
    density: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Возвращает:
      global_vec: (4,) -> [mean_conn, global_efficiency, mean_clustering, interhemi_diff]
      node_strength: (n_roi,) -> средний вес рёбер узла (diag = 0)
    """
    n_roi = int(mat.shape[0])
    w = mat.astype(np.float64, copy=False)
    vals = w[triu_i, triu_j]

    mean_conn = float(np.mean(vals))
    if np.any(inter_mask) and np.any(intra_mask):
        interhemi_diff = float(np.mean(vals[inter_mask]) - np.mean(vals[intra_mask]))
    else:
        interhemi_diff = 0.0

    # Сила узла (нормированная на n_roi - 1, тот же масштаб что mean_conn)
    node_strength = (np.sum(w, axis=1) - np.diag(w)) / float(max(n_roi - 1, 1))

    # Пропорциональный положительный граф (top-density) для топологических метрик
    pos_vals = np.maximum(vals, 0.0)
    k_keep = max(1, int(round(float(density) * len(pos_vals))))
    order = np.argsort(pos_vals)[::-1][:k_keep]
    sel = order[pos_vals[order] > 1e-12]

    if sel.size == 0:
        global_eff = 0.0
        mean_clust = 0.0
    else:
        r_sel = triu_i[sel]
        c_sel = triu_j[sel]
        w_sel = pos_vals[sel]

        # Глобальная эффективность Latora–Marchiori (длина ребра = 1 / w)
        lengths = 1.0 / w_sel
        row_all = np.concatenate([r_sel, c_sel])
        col_all = np.concatenate([c_sel, r_sel])
        len_all = np.concatenate([lengths, lengths])
        graph = csr_matrix((len_all, (row_all, col_all)), shape=(n_roi, n_roi))
        dist = shortest_path(graph, directed=False)
        inv_dist = np.divide(1.0, dist, out=np.zeros_like(dist, dtype=np.float64), where=(dist > 0.0) & np.isfinite(dist))
        np.fill_diagonal(inv_dist, 0.0)
        global_eff = float(np.sum(inv_dist) / float(n_roi * max(n_roi - 1, 1)))

        # Взвешенная кластеризация Onnela et al. (2005)
        w_thr = np.zeros((n_roi, n_roi), dtype=np.float64)
        w_thr[r_sel, c_sel] = w_sel
        w_thr[c_sel, r_sel] = w_sel
        w_max = float(np.max(w_thr))
        w_norm = w_thr / w_max
        w_cbrt = np.cbrt(w_norm)
        tri = np.diag(w_cbrt @ w_cbrt @ w_cbrt)
        deg = np.sum(w_thr > 0.0, axis=1)
        denom = deg * (deg - 1)
        c_i = np.divide(tri, denom, out=np.zeros(n_roi, dtype=np.float64), where=denom > 0)
        mean_clust = float(np.mean(c_i))

    global_vec = np.array([mean_conn, global_eff, mean_clust, interhemi_diff], dtype=np.float64)
    return global_vec, node_strength


def load_connectivity_bundle(
    manifest_path: str | Path,
    conditions: tuple[str, ...] = ("fon", "other", "own"),
    project_root: str | Path | None = None,
    win_sec: float = 4.0,
    overlap: float = 0.5,
    boundary_pad_sec: float = 0.5,
    max_block_sec: float | None = None,
    density: float = 0.20,
    verbose: bool = True,
) -> dict[str, Any]:
    """Загружает общих испытуемых и считает статические графы dwPLI и |imCoh| для EC/EO."""
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.exists():
        raise FileNotFoundError(f"Манифест не найден: {manifest_file}")
    root = manifest_file.parent.parent.parent if project_root is None else Path(project_root).resolve()

    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    roi_names: list[str] = list(manifest.get("roi_names", []))
    items: dict[str, Any] = manifest.get("items", {})
    cond_list = [str(c).lower() for c in conditions]

    by_cond: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in cond_list}
    for meta in items.values():
        c = str(meta.get("condition", "")).lower()
        if c in by_cond:
            by_cond[c][str(meta["subject_id"])] = meta

    common_subjects = sorted(set.intersection(*(set(by_cond[c].keys()) for c in cond_list)))
    if len(common_subjects) < 3:
        raise ValueError(f"Слишком мало общих испытуемых между {cond_list}: {common_subjects}")

    n_subj = len(common_subjects)
    n_cond = len(cond_list)
    n_bands = len(BAND_SPECS)
    n_meas = len(MEASURES)
    n_glob = len(GLOBAL_METRIC_SPECS)
    n_roi = len(roi_names)

    triu_i, triu_j = np.triu_indices(n_roi, k=1)
    is_lh = np.array([rn.endswith("-lh") for rn in roi_names], dtype=bool)
    is_rh = np.array([rn.endswith("-rh") for rn in roi_names], dtype=bool)
    inter_mask = (is_lh[triu_i] & is_rh[triu_j]) | (is_rh[triu_i] & is_lh[triu_j])
    intra_mask = (is_lh[triu_i] & is_lh[triu_j]) | (is_rh[triu_i] & is_rh[triu_j])

    dwpli_ec = np.zeros((n_subj, n_cond, n_bands, n_roi, n_roi), dtype=np.float32)
    dwpli_eo = np.zeros((n_subj, n_cond, n_bands, n_roi, n_roi), dtype=np.float32)
    imcoh_ec = np.zeros((n_subj, n_cond, n_bands, n_roi, n_roi), dtype=np.float32)
    imcoh_eo = np.zeros((n_subj, n_cond, n_bands, n_roi, n_roi), dtype=np.float32)

    global_ec = np.zeros((n_meas, n_subj, n_cond, n_bands, n_glob), dtype=np.float32)
    global_eo = np.zeros((n_meas, n_subj, n_cond, n_bands, n_glob), dtype=np.float32)
    strength_ec = np.zeros((n_meas, n_subj, n_cond, n_bands, n_roi), dtype=np.float32)
    strength_eo = np.zeros((n_meas, n_subj, n_cond, n_bands, n_roi), dtype=np.float32)

    n_win_ec = np.zeros((n_subj, n_cond), dtype=np.int32)
    n_win_eo = np.zeros((n_subj, n_cond), dtype=np.int32)
    n_dropped_ec = np.zeros((n_subj, n_cond), dtype=np.int32)
    n_dropped_eo = np.zeros((n_subj, n_cond), dtype=np.int32)

    obs_rows: list[dict[str, Any]] = []
    win_qc_rows: list[dict[str, Any]] = []

    total_recs = n_subj * n_cond
    done = 0
    for c_idx, cond in enumerate(cond_list):
        subj_infos: list[dict[str, Any]] = []
        for s_idx, sid in enumerate(common_subjects):
            meta = by_cond[cond][sid]
            npy_path = Path(meta["npy_file"])
            npy_path = npy_path if npy_path.is_absolute() else (root / npy_path)
            roi_data = np.load(npy_path)
            if roi_data.shape[0] != n_roi:
                raise ValueError(f"{npy_path}: ожидалось {n_roi} ROI, получено {roi_data.shape[0]}.")

            sfreq = float(meta["sfreq"])
            qc = inspect_roi_qc(roi_data)
            bounds = parse_boundary_times(meta.get("warnings", []))

            ec_iv = _trim_intervals(meta.get("ec_intervals", []), max_block_sec)
            eo_iv = _trim_intervals(meta.get("eo_intervals", []), max_block_sec)
            ec_wins, drop_ec = extract_clean_windows(
                roi_data.shape[1], sfreq, ec_iv, win_sec, overlap, bounds, boundary_pad_sec
            )
            eo_wins, drop_eo = extract_clean_windows(
                roi_data.shape[1], sfreq, eo_iv, win_sec, overlap, bounds, boundary_pad_sec
            )

            res_ec = compute_state_connectivity(roi_data, sfreq, ec_wins, BAND_SPECS, scale_rms=qc["rms"])
            res_eo = compute_state_connectivity(roi_data, sfreq, eo_wins, BAND_SPECS, scale_rms=qc["rms"])

            dwpli_ec[s_idx, c_idx] = res_ec["dwpli"]
            dwpli_eo[s_idx, c_idx] = res_eo["dwpli"]
            imcoh_ec[s_idx, c_idx] = res_ec["imcoh"]
            imcoh_eo[s_idx, c_idx] = res_eo["imcoh"]

            for m_idx, m_name in enumerate(MEASURES):
                for b_idx in range(n_bands):
                    g_ec, st_ec = compute_graph_metrics(
                        res_ec[m_name][b_idx], triu_i, triu_j, inter_mask, intra_mask, density=density
                    )
                    g_eo, st_eo = compute_graph_metrics(
                        res_eo[m_name][b_idx], triu_i, triu_j, inter_mask, intra_mask, density=density
                    )
                    global_ec[m_idx, s_idx, c_idx, b_idx] = g_ec.astype(np.float32)
                    global_eo[m_idx, s_idx, c_idx, b_idx] = g_eo.astype(np.float32)
                    strength_ec[m_idx, s_idx, c_idx, b_idx] = st_ec.astype(np.float32)
                    strength_eo[m_idx, s_idx, c_idx, b_idx] = st_eo.astype(np.float32)

            n_win_ec[s_idx, c_idx] = len(ec_wins)
            n_win_eo[s_idx, c_idx] = len(eo_wins)
            n_dropped_ec[s_idx, c_idx] = drop_ec
            n_dropped_eo[s_idx, c_idx] = drop_eo

            prep = meta.get("preprocess", {}) or {}
            excl_list = prep.get("excluded_components", []) or []
            ec_sec = sum(t1 - t0 for t0, t1 in ec_iv)
            eo_sec = sum(t1 - t0 for t0, t1 in eo_iv)
            subj_infos.append(
                {
                    "subject_id": sid,
                    "qc": qc,
                    "preprocess": prep,
                    "ica_excluded": len(excl_list),
                    "duration_sec": float(meta.get("duration_sec", 0.0)),
                    "ec_sec": float(ec_sec),
                    "eo_sec": float(eo_sec),
                    "n_win_ec": int(len(ec_wins)),
                    "n_win_eo": int(len(eo_wins)),
                }
            )
            win_qc_rows.append(
                {
                    "subject_id": sid,
                    "condition": cond,
                    "n_win_ec": int(len(ec_wins)),
                    "n_win_eo": int(len(eo_wins)),
                    "n_dropped_ec": int(drop_ec),
                    "n_dropped_eo": int(drop_eo),
                    "n_boundaries": int(len(bounds)),
                    "ec_sec": round(float(ec_sec), 2),
                    "eo_sec": round(float(eo_sec), 2),
                    "rms": qc["rms"],
                    "log_rms": math.log(max(qc["rms"], 1e-12)),
                    "ica_excluded": int(len(excl_list)),
                }
            )
            done += 1
            if verbose and (done % 10 == 0 or done == total_recs):
                print(f"  [{done:>2}/{total_recs}] {sid} ({cond}): EC={len(ec_wins)} (drop {drop_ec}), EO={len(eo_wins)} (drop {drop_eo})")

        cov_df = build_technical_covariates(subj_infos)
        cov_df["condition"] = cond
        obs_rows.extend(cov_df.to_dict(orient="records"))

    obs_df = pd.DataFrame(obs_rows)
    base_covs = ["log_rms", "ica_excluded", "n_win_ec", "n_win_eo"]
    obs_df, _ = add_within_subject_covariates(obs_df, base_covs, subject_col="subject_id")

    return {
        "subjects": common_subjects,
        "conditions": cond_list,
        "roi_names": roi_names,
        "band_ids": [b["id"] for b in BAND_SPECS],
        "band_specs": BAND_SPECS,
        "measures": list(MEASURES),
        "global_metric_ids": [g["id"] for g in GLOBAL_METRIC_SPECS],
        "triu_i": triu_i.astype(np.int32),
        "triu_j": triu_j.astype(np.int32),
        "dwpli_ec": dwpli_ec,
        "dwpli_eo": dwpli_eo,
        "imcoh_ec": imcoh_ec,
        "imcoh_eo": imcoh_eo,
        "global_ec": global_ec,
        "global_eo": global_eo,
        "strength_ec": strength_ec,
        "strength_eo": strength_eo,
        "n_win_ec": n_win_ec,
        "n_win_eo": n_win_eo,
        "n_dropped_ec": n_dropped_ec,
        "n_dropped_eo": n_dropped_eo,
        "obs_df": obs_df,
        "win_qc_df": pd.DataFrame(win_qc_rows),
        "win_sec": float(win_sec),
        "overlap": float(overlap),
        "boundary_pad_sec": float(boundary_pad_sec),
        "density": float(density),
    }


def _state_cov_cols(state: str) -> list[str]:
    if state == "EC":
        return ["log_rms_within", "ica_excluded_within", "n_win_ec_within"]
    if state == "EO":
        return ["log_rms_within", "ica_excluded_within", "n_win_eo_within"]
    return ["log_rms_within", "ica_excluded_within", "n_win_ec_within", "n_win_eo_within"]


def _get_mats(bundle: dict[str, Any], measure: str) -> tuple[np.ndarray, np.ndarray]:
    if measure == "dwpli":
        return bundle["dwpli_ec"], bundle["dwpli_eo"]
    return bundle["imcoh_ec"], bundle["imcoh_eo"]


def _rm_anova_vectorized(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Векторизованный однофакторный дисперсионный анализ с повторными измерениями.
    cube: (N, C, E). Возвращает (f_stat, p_val) формы (E,).
    """
    y = np.asarray(cube, dtype=np.float64)
    n_subj, n_cond, n_feat = y.shape
    grand = np.mean(y, axis=(0, 1), keepdims=True)
    mean_s = np.mean(y, axis=1, keepdims=True)
    mean_c = np.mean(y, axis=0, keepdims=True)

    ss_c = n_subj * np.sum((mean_c - grand) ** 2, axis=1)[0]
    ss_s = n_cond * np.sum((mean_s - grand) ** 2, axis=0)[0]
    ss_tot = np.sum((y - grand) ** 2, axis=(0, 1))
    ss_e = np.maximum(ss_tot - ss_c - ss_s, 0.0)

    df1 = max(1, n_cond - 1)
    df2 = max(1, (n_subj - 1) * (n_cond - 1))
    ms_c = ss_c / float(df1)
    ms_e = ss_e / float(df2)
    f_vals = np.divide(ms_c, ms_e, out=np.zeros(n_feat, dtype=np.float64), where=ms_e > 1e-30)
    p_vals = stats.f.sf(f_vals, df1, df2)
    return f_vals, p_vals


def _safe_float(val: Any) -> float | None:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def evaluate_edge_ec_eo(bundle: dict[str, Any]) -> pd.DataFrame:
    """Позитивный контроль: парный t-тест ЗГ vs ОГ по 2278 рёбрам (BH FDR внутри диапазона)."""
    conds = bundle["conditions"]
    roi_names = bundle["roi_names"]
    triu_i = bundle["triu_i"]
    triu_j = bundle["triu_j"]
    n_subj = len(bundle["subjects"])
    n_edges = len(triu_i)
    df_t = max(1, n_subj - 1)

    rows: list[dict[str, Any]] = []
    for measure in bundle["measures"]:
        m_ec, m_eo = _get_mats(bundle, measure)
        for c_idx, cond in enumerate(conds):
            for b_idx, bspec in enumerate(bundle["band_specs"]):
                e_ec = m_ec[:, c_idx, b_idx, triu_i, triu_j].astype(np.float64)
                e_eo = m_eo[:, c_idx, b_idx, triu_i, triu_j].astype(np.float64)
                diff = e_ec - e_eo
                mean_d = np.mean(diff, axis=0)
                sd_d = np.std(diff, axis=0, ddof=1)
                se_d = sd_d / math.sqrt(n_subj)
                t_vals = np.divide(mean_d, se_d, out=np.zeros(n_edges, dtype=np.float64), where=se_d > 1e-15)
                p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_t)
                q_vals = fdr_bh(p_vals)

                best = int(np.argmax(np.abs(t_vals)))
                best_t = float(t_vals[best])
                n_agree = int(np.sum(diff[:, best] > 0.0)) if best_t >= 0.0 else int(np.sum(diff[:, best] < 0.0))
                rows.append(
                    {
                        "measure": measure,
                        "condition": cond,
                        "band_id": bspec["id"],
                        "band_label": bspec["label_ru"],
                        "mean_ec": float(np.mean(e_ec)),
                        "mean_eo": float(np.mean(e_eo)),
                        "mean_diff": float(np.mean(diff)),
                        "n_fdr": int(np.sum(q_vals < 0.05)),
                        "n_p05": int(np.sum(p_vals < 0.05)),
                        "top_t": best_t,
                        "top_p": float(p_vals[best]),
                        "top_q": float(q_vals[best]),
                        "top_agree": n_agree,
                        "top_edge": f"{roi_names[triu_i[best]]} <-> {roi_names[triu_j[best]]}",
                    }
                )
    return pd.DataFrame(rows)


def _loso_max_p(
    df_long: pd.DataFrame,
    subjects: list[str],
    cov_cols: list[str],
    reference: str,
) -> float:
    max_p = 0.0
    for sid in subjects:
        sub = df_long[df_long["subject_id"] != sid]
        fit = fit_condition_mixed_effects(
            sub, value_col="value", condition_col="condition", subject_col="subject_id",
            covariate_cols=cov_cols, reference=reference,
        )
        p = float(fit["p_omnibus"])
        if math.isfinite(p) and p > max_p:
            max_p = p
    return max_p


def run_global_lmm(bundle: dict[str, Any]) -> pd.DataFrame:
    """LMM fon/other/own по 4 глобальным графовым метрикам (raw vs clean, FDR по 7 диапазонам)."""
    subjects = bundle["subjects"]
    conds = bundle["conditions"]
    ref = "fon" if "fon" in conds else conds[0]
    obs_df = bundle["obs_df"]
    n_subj = len(subjects)
    n_cond = len(conds)

    base_rows: list[dict[str, Any]] = []
    for m_idx, measure in enumerate(bundle["measures"]):
        g_ec = bundle["global_ec"][m_idx]
        g_eo = bundle["global_eo"][m_idx]
        for g_idx, gspec in enumerate(GLOBAL_METRIC_SPECS):
            for state in ("EC", "EO", "EC-EO"):
                cov_cols = _state_cov_cols(state)
                for b_idx, bspec in enumerate(bundle["band_specs"]):
                    if state == "EC":
                        cube = g_ec[:, :, b_idx, g_idx].astype(np.float64)
                    elif state == "EO":
                        cube = g_eo[:, :, b_idx, g_idx].astype(np.float64)
                    else:
                        cube = (g_ec[:, :, b_idx, g_idx] - g_eo[:, :, b_idx, g_idx]).astype(np.float64)

                    icc_val = float(compute_icc_3_1(cube[:, :, None])[0])
                    vals_long = np.empty(n_subj * n_cond, dtype=np.float64)
                    for c_idx in range(n_cond):
                        vals_long[c_idx * n_subj : (c_idx + 1) * n_subj] = cube[:, c_idx]

                    df_long = obs_df.copy()
                    df_long["value"] = vals_long
                    fit_raw = fit_condition_mixed_effects(
                        df_long, value_col="value", condition_col="condition", subject_col="subject_id",
                        covariate_cols=None, reference=ref,
                    )
                    fit_cln = fit_condition_mixed_effects(
                        df_long, value_col="value", condition_col="condition", subject_col="subject_id",
                        covariate_cols=cov_cols, reference=ref,
                    )
                    loso_p = _loso_max_p(df_long, subjects, cov_cols, ref) if fit_cln["p_omnibus"] < 0.05 else np.nan

                    row: dict[str, Any] = {
                        "measure": measure,
                        "metric_id": gspec["id"],
                        "metric_label": gspec["label_ru"],
                        "state": state,
                        "band_id": bspec["id"],
                        "band_label": bspec["label_ru"],
                        "mean_icc": icc_val,
                        "raw_f": float(fit_raw["f_stat"]),
                        "raw_p": float(fit_raw["p_omnibus"]),
                        "clean_f": float(fit_cln["f_stat"]),
                        "clean_p": float(fit_cln["p_omnibus"]),
                        "clean_loso_max_p": float(loso_p) if math.isfinite(loso_p) else np.nan,
                    }
                    for c_key, c_info in fit_cln["contrasts"].items():
                        row[f"est_{c_key}"] = float(c_info["estimate"])
                        row[f"p_{c_key}"] = float(c_info["p"])
                    for cov_k, cov_info in fit_cln["covariate_effects"].items():
                        row[f"cov_p_{cov_k}"] = float(cov_info["p"])
                    base_rows.append(row)

    df_out = pd.DataFrame(base_rows)
    df_out["raw_q"] = 1.0
    df_out["clean_q"] = 1.0
    for (_, _, _), idx in df_out.groupby(["measure", "metric_id", "state"]).groups.items():
        df_out.loc[idx, "raw_q"] = fdr_bh(df_out.loc[idx, "raw_p"].to_numpy(dtype=np.float64))
        df_out.loc[idx, "clean_q"] = fdr_bh(df_out.loc[idx, "clean_p"].to_numpy(dtype=np.float64))
    return df_out


def run_node_strength_lmm(
    bundle: dict[str, Any],
    lang: str = "ru",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LMM fon/other/own по узловой силе (68 ROI), FDR внутри measure × band × state."""
    subjects = bundle["subjects"]
    conds = bundle["conditions"]
    roi_names = bundle["roi_names"]
    ref = "fon" if "fon" in conds else conds[0]
    obs_df = bundle["obs_df"]
    n_subj = len(subjects)
    n_cond = len(conds)
    n_roi = len(roi_names)

    summary_rows: list[dict[str, Any]] = []
    roi_rows: list[dict[str, Any]] = []

    for m_idx, measure in enumerate(bundle["measures"]):
        s_ec = bundle["strength_ec"][m_idx]
        s_eo = bundle["strength_eo"][m_idx]
        for b_idx, bspec in enumerate(bundle["band_specs"]):
            for state in ("EC", "EO", "EC-EO"):
                cov_cols = _state_cov_cols(state)
                if state == "EC":
                    cube = s_ec[:, :, b_idx, :].astype(np.float64)
                elif state == "EO":
                    cube = s_eo[:, :, b_idx, :].astype(np.float64)
                else:
                    cube = (s_ec[:, :, b_idx, :] - s_eo[:, :, b_idx, :]).astype(np.float64)

                icc_vals = compute_icc_3_1(cube)
                raw_f = np.zeros(n_roi, dtype=np.float64)
                raw_p = np.ones(n_roi, dtype=np.float64)
                cln_f = np.zeros(n_roi, dtype=np.float64)
                cln_p = np.ones(n_roi, dtype=np.float64)
                cln_fits: list[dict[str, Any]] = []
                raw_fits: list[dict[str, Any]] = []

                df_long = obs_df.copy()
                for r in range(n_roi):
                    vals_long = np.empty(n_subj * n_cond, dtype=np.float64)
                    for c_idx in range(n_cond):
                        vals_long[c_idx * n_subj : (c_idx + 1) * n_subj] = cube[:, c_idx, r]
                    df_long["value"] = vals_long
                    fr = fit_condition_mixed_effects(
                        df_long, value_col="value", condition_col="condition", subject_col="subject_id",
                        covariate_cols=None, reference=ref,
                    )
                    fc = fit_condition_mixed_effects(
                        df_long, value_col="value", condition_col="condition", subject_col="subject_id",
                        covariate_cols=cov_cols, reference=ref,
                    )
                    raw_f[r] = float(fr["f_stat"])
                    raw_p[r] = float(fr["p_omnibus"])
                    cln_f[r] = float(fc["f_stat"])
                    cln_p[r] = float(fc["p_omnibus"])
                    raw_fits.append(fr)
                    cln_fits.append(fc)

                raw_q = fdr_bh(raw_p)
                cln_q = fdr_bh(cln_p)
                best_r = int(np.argmax(cln_f))
                summary_rows.append(
                    {
                        "measure": measure,
                        "band_id": bspec["id"],
                        "band_label": bspec["label_ru"],
                        "state": state,
                        "raw_n_fdr": int(np.sum(raw_q < 0.05)),
                        "clean_n_fdr": int(np.sum(cln_q < 0.05)),
                        "raw_n_p05": int(np.sum(raw_p < 0.05)),
                        "clean_n_p05": int(np.sum(cln_p < 0.05)),
                        "mean_icc": float(np.mean(icc_vals)),
                        "clean_max_f": float(cln_f[best_r]),
                        "clean_top_roi_raw": roi_names[best_r],
                        "clean_top_roi": translate_roi_name(roi_names[best_r], lang=lang, include_raw=False),
                    }
                )

                for r in range(n_roi):
                    row: dict[str, Any] = {
                        "measure": measure,
                        "band_id": bspec["id"],
                        "state": state,
                        "roi_idx": r,
                        "raw_name": roi_names[r],
                        "loc_name": translate_roi_name(roi_names[r], lang=lang, include_raw=False),
                        "icc": float(icc_vals[r]),
                        "raw_f": float(raw_f[r]),
                        "raw_p": float(raw_p[r]),
                        "raw_q": float(raw_q[r]),
                        "clean_f": float(cln_f[r]),
                        "clean_p": float(cln_p[r]),
                        "clean_q": float(cln_q[r]),
                    }
                    for c_key, c_info in cln_fits[r]["contrasts"].items():
                        row[f"est_{c_key}"] = float(c_info["estimate"])
                        row[f"p_{c_key}"] = float(c_info["p"])
                        row[f"raw_est_{c_key}"] = float(raw_fits[r]["contrasts"][c_key]["estimate"])
                    for cov_k, cov_info in cln_fits[r]["covariate_effects"].items():
                        row[f"cov_p_{cov_k}"] = float(cov_info["p"])
                    roi_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(roi_rows)


def run_edge_condition_screen(
    bundle: dict[str, Any],
    max_candidates_per_slice: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Векторизованный RM-ANOVA скрининг по всем 2278 рёбрам (fon vs other vs own)
    с точной проверкой clean LMM на топ-кандидатах (q < 0.05 или p < 0.01).
    """
    subjects = bundle["subjects"]
    conds = bundle["conditions"]
    roi_names = bundle["roi_names"]
    triu_i = bundle["triu_i"]
    triu_j = bundle["triu_j"]
    ref = "fon" if "fon" in conds else conds[0]
    obs_df = bundle["obs_df"]
    n_subj = len(subjects)
    n_cond = len(conds)

    summary_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []

    for measure in bundle["measures"]:
        m_ec, m_eo = _get_mats(bundle, measure)
        for b_idx, bspec in enumerate(bundle["band_specs"]):
            for state in ("EC", "EO", "EC-EO"):
                cov_cols = _state_cov_cols(state)
                if state == "EC":
                    cube = m_ec[:, :, b_idx, triu_i, triu_j].astype(np.float64)
                elif state == "EO":
                    cube = m_eo[:, :, b_idx, triu_i, triu_j].astype(np.float64)
                else:
                    cube = (m_ec[:, :, b_idx, triu_i, triu_j] - m_eo[:, :, b_idx, triu_i, triu_j]).astype(np.float64)

                f_vals, p_vals = _rm_anova_vectorized(cube)
                q_vals = fdr_bh(p_vals)
                n_fdr = int(np.sum(q_vals < 0.05))
                n_p05 = int(np.sum(p_vals < 0.05))
                best_e = int(np.argmax(f_vals))

                order = np.argsort(p_vals)
                n_check = min(max_candidates_per_slice, max(n_fdr, 10))
                cand_idx = [int(e) for e in order[:n_check] if p_vals[e] < 0.01 or q_vals[e] < 0.05]

                n_cln_p01 = 0
                best_cln_f = np.nan
                best_cln_p = np.nan
                df_long = obs_df.copy()
                for e_idx in cand_idx:
                    vals_long = np.empty(n_subj * n_cond, dtype=np.float64)
                    for c_idx in range(n_cond):
                        vals_long[c_idx * n_subj : (c_idx + 1) * n_subj] = cube[:, c_idx, e_idx]
                    df_long["value"] = vals_long
                    fc = fit_condition_mixed_effects(
                        df_long, value_col="value", condition_col="condition", subject_col="subject_id",
                        covariate_cols=cov_cols, reference=ref,
                    )
                    cp = float(fc["p_omnibus"])
                    cf = float(fc["f_stat"])
                    if cp < 0.01:
                        n_cln_p01 += 1
                    if not math.isfinite(best_cln_f) or cf > best_cln_f:
                        best_cln_f = cf
                        best_cln_p = cp

                    ri, rj = int(triu_i[e_idx]), int(triu_j[e_idx])
                    tr: dict[str, Any] = {
                        "measure": measure,
                        "band_id": bspec["id"],
                        "state": state,
                        "roi_i": roi_names[ri],
                        "roi_j": roi_names[rj],
                        "raw_f": float(f_vals[e_idx]),
                        "raw_p": float(p_vals[e_idx]),
                        "raw_q": float(q_vals[e_idx]),
                        "clean_f": cf,
                        "clean_p": cp,
                    }
                    for c_key, c_info in fc["contrasts"].items():
                        tr[f"est_{c_key}"] = float(c_info["estimate"])
                        tr[f"p_{c_key}"] = float(c_info["p"])
                    for cov_k, cov_info in fc["covariate_effects"].items():
                        tr[f"cov_p_{cov_k}"] = float(cov_info["p"])
                    top_rows.append(tr)

                summary_rows.append(
                    {
                        "measure": measure,
                        "band_id": bspec["id"],
                        "band_label": bspec["label_ru"],
                        "state": state,
                        "raw_n_fdr": n_fdr,
                        "raw_n_p05": n_p05,
                        "raw_max_f": float(f_vals[best_e]),
                        "raw_top_edge": f"{roi_names[triu_i[best_e]]} <-> {roi_names[triu_j[best_e]]}",
                        "n_checked_clean": len(cand_idx),
                        "n_checked_clean_p01": n_cln_p01,
                        "checked_max_clean_f": float(best_cln_f) if math.isfinite(best_cln_f) else np.nan,
                        "checked_min_clean_p": float(best_cln_p) if math.isfinite(best_cln_p) else np.nan,
                    }
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(top_rows)


def run_phase3a_pipeline(
    manifest_path: str | Path,
    conditions: tuple[str, ...] = ("fon", "other", "own"),
    project_root: str | Path | None = None,
    win_sec: float = 4.0,
    overlap: float = 0.5,
    boundary_pad_sec: float = 0.5,
    max_block_sec: float | None = None,
    density: float = 0.20,
    lang: str = "ru",
    verbose: bool = True,
) -> dict[str, Any]:
    bundle = load_connectivity_bundle(
        manifest_path=manifest_path,
        conditions=conditions,
        project_root=project_root,
        win_sec=win_sec,
        overlap=overlap,
        boundary_pad_sec=boundary_pad_sec,
        max_block_sec=max_block_sec,
        density=density,
        verbose=verbose,
    )
    edge_ec_eo = evaluate_edge_ec_eo(bundle)
    global_lmm = run_global_lmm(bundle)
    node_sum, node_roi = run_node_strength_lmm(bundle, lang=lang)
    edge_sum, edge_top = run_edge_condition_screen(bundle)
    return {
        "bundle": bundle,
        "edge_ec_eo": edge_ec_eo,
        "global_lmm": global_lmm,
        "node_summary": node_sum,
        "node_roi": node_roi,
        "edge_screen_summary": edge_sum,
        "edge_lmm_top": edge_top,
    }