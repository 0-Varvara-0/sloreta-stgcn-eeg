from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from src.analysis.group_comparison import BAND_SPECS, inspect_roi_qc
from src.viz.i18n import translate_roi_name

MEASURES: tuple[str, ...] = ("dwpli", "imcoh")
MEASURE_LABELS_RU: dict[str, str] = {
    "dwpli": "dwPLI (debiased WPLI²)",
    "imcoh": "|imCoh| (мнимая когерентность)",
}

GLOBAL_METRIC_SPECS: list[dict[str, str]] = [
    {"id": "mean_conn", "label_ru": "Средняя связность (все 2278 рёбер)"},
    {"id": "global_efficiency", "label_ru": "Глобальная эффективность"},
    {"id": "mean_clustering", "label_ru": "Средняя кластеризация (Onnela)"},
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
        spec = np.fft.rfft(seg, axis=1)[:, f_all_mask]
        fr = spec.real.T
        fi = spec.imag.T
        sum_psd += fr * fr + fi * fi
        im = fi[:, :, None] * fr[:, None, :] - fr[:, :, None] * fi[:, None, :]
        sum_im += im
        sum_abs_im += np.abs(im)
        sum_im2 += im * im

    num_dw = sum_im * sum_im - sum_im2
    den_dw = sum_abs_im * sum_abs_im - sum_im2
    dwpli_f = np.divide(num_dw, den_dw, out=np.zeros_like(num_dw), where=den_dw > 1e-30)
    dwpli_f = np.clip(dwpli_f, -1.0, 1.0)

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

    node_strength = (np.sum(w, axis=1) - np.diag(w)) / float(max(n_roi - 1, 1))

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

        lengths = 1.0 / w_sel
        row_all = np.concatenate([r_sel, c_sel])
        col_all = np.concatenate([c_sel, r_sel])
        len_all = np.concatenate([lengths, lengths])
        graph = csr_matrix((len_all, (row_all, col_all)), shape=(n_roi, n_roi))
        dist = shortest_path(graph, directed=False)
        inv_dist = np.divide(1.0, dist, out=np.zeros_like(dist, dtype=np.float64), where=(dist > 0.0) & np.isfinite(dist))
        np.fill_diagonal(inv_dist, 0.0)
        global_eff = float(np.sum(inv_dist) / float(n_roi * max(n_roi - 1, 1)))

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


def compute_single_recording_graph(
    roi_data: np.ndarray,
    sfreq: float,
    roi_names: list[str],
    intervals: list[tuple[float, float]] | None = None,
    measure: str = "dwpli",
    band_id: str = "alpha",
    win_sec: float = 4.0,
    overlap: float = 0.5,
    density: float = 0.20,
    top_edges_k: int = 40,
    lang: str = "ru",
) -> dict[str, Any]:
    """Строит статический граф связности (68x68), метрики и топ-рёбра для одной записи."""
    m_low = measure.lower().strip()
    if m_low not in MEASURES:
        raise ValueError(f"Неизвестная мера связности '{measure}'. Доступны: {MEASURES}.")

    band_spec = next((b for b in BAND_SPECS if b["id"] == band_id), None)
    if band_spec is None:
        raise ValueError(f"Неизвестный частотный диапазон '{band_id}'.")

    arr = np.asarray(roi_data, dtype=np.float32)
    n_roi, n_samples = int(arr.shape[0]), int(arr.shape[1])
    if not intervals:
        use_intervals = [(0.0, float(n_samples) / float(sfreq))]
    else:
        use_intervals = [(float(t0), float(t1)) for t0, t1 in intervals if float(t1) > float(t0)]

    windows: list[tuple[int, int]] = []
    for cur_win in (float(win_sec), 2.0, 1.0):
        windows, _ = extract_clean_windows(
            n_samples=n_samples,
            sfreq=sfreq,
            intervals=use_intervals,
            win_sec=cur_win,
            overlap=overlap,
        )
        if len(windows) >= 2:
            break

    if len(windows) < 2:
        raise ValueError("Слишком короткий сегмент для расчёта графа связности (нужно >= 2 окон).")

    qc = inspect_roi_qc(arr)
    conn = compute_state_connectivity(
        arr, sfreq, windows, bands=[band_spec], scale_rms=qc["rms"]
    )
    mat = conn[m_low][0]

    triu_i, triu_j = np.triu_indices(n_roi, k=1)
    is_lh = np.array([rn.endswith("-lh") for rn in roi_names], dtype=bool)
    is_rh = np.array([rn.endswith("-rh") for rn in roi_names], dtype=bool)
    inter_mask = (is_lh[triu_i] & is_rh[triu_j]) | (is_rh[triu_i] & is_lh[triu_j])
    intra_mask = (is_lh[triu_i] & is_lh[triu_j]) | (is_rh[triu_i] & is_rh[triu_j])

    global_vec, node_strength = compute_graph_metrics(
        mat, triu_i, triu_j, inter_mask, intra_mask, density=density
    )

    edge_vals = mat[triu_i, triu_j].astype(np.float64)
    pos_idx = np.where(edge_vals > 1e-9)[0]
    order = pos_idx[np.argsort(edge_vals[pos_idx])[::-1][: int(top_edges_k)]]

    top_edges: list[dict[str, Any]] = []
    for e_idx in order:
        ri, rj = int(triu_i[e_idx]), int(triu_j[e_idx])
        raw_i = roi_names[ri] if ri < len(roi_names) else f"ROI_{ri + 1}"
        raw_j = roi_names[rj] if rj < len(roi_names) else f"ROI_{rj + 1}"
        top_edges.append(
            {
                "roi_i": ri,
                "roi_j": rj,
                "raw_i": raw_i,
                "raw_j": raw_j,
                "loc_i": translate_roi_name(raw_i, lang=lang, include_raw=False),
                "loc_j": translate_roi_name(raw_j, lang=lang, include_raw=False),
                "weight": float(edge_vals[e_idx]),
            }
        )

    return {
        "measure": m_low,
        "measure_label": MEASURE_LABELS_RU.get(m_low, m_low),
        "band_id": str(band_spec["id"]),
        "band_label": str(band_spec["label_ru" if lang == "ru" else "label_en"]),
        "n_windows": int(len(windows)),
        "density": float(density),
        "matrix": mat.astype(np.float32),
        "node_strength": node_strength.astype(np.float32),
        "global_metrics": {
            "mean_conn": float(global_vec[0]),
            "global_efficiency": float(global_vec[1]),
            "mean_clustering": float(global_vec[2]),
            "interhemi_diff": float(global_vec[3]),
        },
        "top_edges": top_edges,
    }