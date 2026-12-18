from __future__ import annotations

from itertools import permutations
import math
from typing import Any

import numpy as np

try:
    import pywt
except ImportError:
    pywt = None  # type: ignore[assignment]

DEFAULT_MORLET_FREQS: tuple[float, ...] = (1.5, 2.16, 3.12, 4.5, 6.48, 9.34, 13.47, 19.42, 28.0)
DEFAULT_DYADIC_BANDS: tuple[tuple[float, float], ...] = (
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 16.0),
    (16.0, 32.0),
)


def _extract_windows_with_times(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]] | None = None,
    win_sec: float = 4.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Нарезает матрицу (68, T) на однородные окна (W, 68, L) и возвращает центры окон (W,).
    """
    arr = np.asarray(roi_data, dtype=np.float32)
    n_rois, n_samples = arr.shape
    if intervals is None:
        intervals = [(0.0, float(n_samples) / float(sfreq))]

    win_samples = max(64, int(round(win_sec * sfreq)))
    step_samples = max(8, int(round(win_samples * (1.0 - overlap))))

    windows: list[np.ndarray] = []
    times: list[float] = []

    for t0, t1 in intervals:
        i0 = max(0, int(round(float(t0) * sfreq)))
        i1 = min(n_samples, int(round(float(t1) * sfreq)))
        seg_len = i1 - i0
        if seg_len < win_samples:
            continue
        for pos in range(i0, i1 - win_samples + 1, step_samples):
            windows.append(arr[:, pos : pos + win_samples])
            times.append((pos + 0.5 * win_samples) / float(sfreq))

    if not windows:
        # Фолбэк для очень коротких сегментов: берём самый длинный доступный кусок
        best_seg: tuple[int, int] | None = None
        best_len = 0
        for t0, t1 in intervals:
            i0 = max(0, int(round(float(t0) * sfreq)))
            i1 = min(n_samples, int(round(float(t1) * sfreq)))
            if (i1 - i0) > best_len:
                best_len = i1 - i0
                best_seg = (i0, i1)
        if best_seg is None or best_len < 32:
            raise ValueError("Недостаточно отсчётов в интервалах для расчёта нелинейных метрик.")
        i0, i1 = best_seg
        windows.append(arr[:, i0:i1])
        times.append(0.5 * (i0 + i1) / float(sfreq))

    return np.stack(windows, axis=0), np.asarray(times, dtype=np.float64)


def _shannon_entropy_norm(probs: np.ndarray) -> np.ndarray:
    n_states = probs.shape[-1]
    if n_states <= 1:
        return np.zeros(probs.shape[:-1], dtype=np.float64)
    p_safe = np.maximum(probs, 1e-30)
    h = -np.sum(np.where(probs > 0.0, probs * np.log(p_safe), 0.0), axis=-1) / math.log(n_states)
    return np.clip(h, 0.0, 1.0)


def _build_morlet_fft_bank(
    n_samples: int,
    sfreq: float,
    center_freqs: tuple[float, ...],
    n_cycles: float = 5.0,
    scale_norm: str = "octave",
) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    bank = np.empty((len(center_freqs), len(freqs)), dtype=np.float64)
    for i, fc in enumerate(center_freqs):
        sigma_f = float(fc) / float(n_cycles)
        g = np.exp(-0.5 * ((freqs - float(fc)) / sigma_f) ** 2)
        g[0] = 0.0
        if scale_norm == "octave":
            # Пик = 1 -> площадь |H|^2 ∝ sigma_f ∝ f_c (октавная энергия, согласуется с dyadic/DWT)
            bank[i] = g
        elif scale_norm == "l2":
            # Legacy-режим: единичная L2-норма (даёт немонотонное смещение на 1/f-спектре)
            norm = math.sqrt(float(np.sum(g ** 2)))
            bank[i] = g / max(norm, 1e-18)
        else:
            raise ValueError(f"Неизвестный режим нормировки Morlet '{scale_norm}'. Используйте: octave | l2.")
    return bank


def _morlet_scale_probs(
    windows: np.ndarray,
    sfreq: float,
    center_freqs: tuple[float, ...],
    n_cycles: float = 5.0,
    scale_norm: str = "octave",
) -> tuple[np.ndarray, list[str]]:
    n_samples = windows.shape[-1]
    taper = np.hanning(n_samples).astype(np.float64)[None, None, :]
    x = (windows.astype(np.float64) - np.mean(windows, axis=-1, keepdims=True)) * taper
    fft_x = np.fft.rfft(x, axis=-1)
    psd = fft_x.real ** 2 + fft_x.imag ** 2
    bank = _build_morlet_fft_bank(
        n_samples, sfreq, center_freqs, n_cycles=n_cycles, scale_norm=scale_norm
    )
    energies = np.einsum("wrf,sf->wrs", psd, bank ** 2, optimize=True)
    total = np.sum(energies, axis=-1, keepdims=True)
    probs = np.divide(
        energies,
        total,
        out=np.full_like(energies, 1.0 / float(len(center_freqs))),
        where=total > 1e-24,
    )
    labels = [f"{fc:.1f} Hz" for fc in center_freqs]
    return probs, labels


def _dyadic_scale_probs(
    windows: np.ndarray,
    sfreq: float,
    f_edges: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, list[str]]:
    n_win, n_rois, n_samples = windows.shape
    taper = np.hanning(n_samples).astype(np.float64)[None, None, :]
    x = (windows.astype(np.float64) - np.mean(windows, axis=-1, keepdims=True)) * taper
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    psd = np.abs(np.fft.rfft(x, axis=-1)) ** 2

    energies = np.empty((n_win, n_rois, len(f_edges)), dtype=np.float64)
    labels: list[str] = []
    for i, (f0, f1) in enumerate(f_edges):
        mask = (freqs >= f0) & (freqs < f1)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (f0 + f1))))
            mask[nearest] = True
        energies[:, :, i] = np.sum(psd[:, :, mask], axis=-1)
        labels.append(f"{f0:g}-{f1:g} Hz")

    total = np.sum(energies, axis=-1, keepdims=True)
    probs = np.divide(
        energies,
        total,
        out=np.full_like(energies, 1.0 / float(len(f_edges))),
        where=total > 1e-24,
    )
    return probs, labels


def _dwt_scale_probs(
    windows: np.ndarray,
    sfreq: float,
    wavelet: str = "db4",
    fmin: float = 1.0,
    fmax: float = 32.0,
) -> tuple[np.ndarray, list[str]]:
    if pywt is None:
        raise ImportError(
            "Пакет PyWavelets не установлен. Используйте method='morlet' / 'dyadic' "
            "или выполните: pip install PyWavelets"
        )
    n_win, n_rois, n_samples = windows.shape
    max_lvl = pywt.dwt_max_level(n_samples, pywt.Wavelet(wavelet).dec_len)
    level = max(2, min(6, max_lvl))
    coeffs_sample = pywt.wavedec(windows[0, 0], wavelet, level=level)
    # coeffs = [cA_L, cD_L, cD_{L-1}, ..., cD_1]
    keep_indices: list[int] = []
    labels: list[str] = []
    nyq = sfreq / 2.0
    for idx in range(1, len(coeffs_sample)):
        d_lvl = len(coeffs_sample) - idx
        hi = nyq / (2.0 ** (d_lvl - 1))
        lo = nyq / (2.0 ** d_lvl)
        if hi > fmin and lo < fmax:
            keep_indices.append(idx)
            labels.append(f"D{d_lvl} ({lo:.1f}-{hi:.1f} Hz)")
    if not keep_indices:
        keep_indices = list(range(1, len(coeffs_sample)))
        labels = [f"D{len(coeffs_sample) - i}" for i in keep_indices]

    energies = np.empty((n_win, n_rois, len(keep_indices)), dtype=np.float64)
    for w in range(n_win):
        coeffs = pywt.wavedec(windows[w].astype(np.float64), wavelet, level=level, axis=-1)
        for s_i, c_idx in enumerate(keep_indices):
            energies[w, :, s_i] = np.sum(coeffs[c_idx] ** 2, axis=-1)

    total = np.sum(energies, axis=-1, keepdims=True)
    probs = np.divide(
        energies,
        total,
        out=np.full_like(energies, 1.0 / float(len(keep_indices))),
        where=total > 1e-24,
    )
    return probs, labels


def compute_rosso_wavelet_entropy(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]] | None = None,
    method: str = "morlet",
    win_sec: float = 4.0,
    overlap: float = 0.5,
    n_cycles: float = 5.0,
    wavelet: str = "db4",
    scale_norm: str = "octave",
    morlet_freqs: tuple[float, ...] = DEFAULT_MORLET_FREQS,
) -> dict[str, Any]:
    """
    Нормализованная вейвлет-энтропия Шеннона (Россо, H_WS ∈ [0, 1]) по 68 зонам.
    method:
      - 'morlet': постоянные по Q комплексные вейвлеты Морле (чистый NumPy, без PyWavelets);
      - 'dyadic': октавные полосы 1–32 Гц (парсевалева энергия, аналог DWT);
      - 'dwt': дискретное ортогональное вейвлет-разложение db4 (требует PyWavelets).
    """
    windows, win_times = _extract_windows_with_times(
        roi_data, sfreq, intervals=intervals, win_sec=win_sec, overlap=overlap
    )
    m_low = method.lower()
    if m_low == "morlet":
        valid_freqs = tuple(fc for fc in morlet_freqs if float(fc) < 0.45 * float(sfreq))
        if not valid_freqs:
            raise ValueError("Все частоты Morlet слишком близки к частоте Найквиста.")
        probs, scale_labels = _morlet_scale_probs(
            windows, sfreq, valid_freqs, n_cycles=n_cycles, scale_norm=scale_norm
        )
    elif m_low == "dyadic":
        probs, scale_labels = _dyadic_scale_probs(windows, sfreq, DEFAULT_DYADIC_BANDS)
    elif m_low == "dwt":
        probs, scale_labels = _dwt_scale_probs(windows, sfreq, wavelet=wavelet)
    else:
        raise ValueError(f"Неизвестный метод вейвлет-энтропии '{method}'.")

    h_win = _shannon_entropy_norm(probs)  # (W, 68)
    return {
        "method": m_low,
        "n_windows": int(h_win.shape[0]),
        "win_times": win_times,
        "windows": h_win.astype(np.float32),
        "mean": np.mean(h_win, axis=0).astype(np.float64),
        "std": np.std(h_win, axis=0, ddof=1 if h_win.shape[0] > 1 else 0).astype(np.float64),
        "rel_energy": np.mean(probs, axis=0).astype(np.float64),
        "scale_labels": scale_labels,
    }


def compute_entropy_complexity_plane(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]] | None = None,
    order: int = 4,
    delay: int = 2,
    win_sec: float = 4.0,
    overlap: float = 0.5,
) -> dict[str, Any]:
    """
    Плоскость «энтропия — сложность» Россо (Bandt–Pompe + Martin–Plastino–Rosso, 2007):
      - H_PE  ∈ [0, 1]: нормализованная перестановочная энтропия;
      - C_MPR ∈ [0, 1]: статистическая сложность на основе дивергенции Йенсена–Шеннона.
    """
    windows, win_times = _extract_windows_with_times(
        roi_data, sfreq, intervals=intervals, win_sec=win_sec, overlap=overlap
    )
    n_win, n_rois, n_samples = windows.shape
    n_perm = math.factorial(order)
    span = (order - 1) * delay
    n_pat = n_samples - span
    if n_pat < 2:
        raise ValueError("Длина окна слишком мала для заданных order/delay.")

    weights = np.array([order ** (order - 1 - k) for k in range(order)], dtype=np.int32)
    perm_hashes = np.array(
        [sum(p[k] * int(weights[k]) for k in range(order)) for p in permutations(range(order))],
        dtype=np.int32,
    )
    sort_ord = np.argsort(perm_hashes)
    perm_hashes_sorted = perm_hashes[sort_ord]

    pe_star = np.zeros(n_perm, dtype=np.float64)
    pe_star[0] = 1.0
    p_u = np.full(n_perm, 1.0 / float(n_perm), dtype=np.float64)
    log_n = math.log(n_perm)
    m_star = 0.5 * (pe_star + p_u)
    s_m_star = -float(np.sum(np.where(m_star > 0.0, m_star * np.log(np.maximum(m_star, 1e-30)), 0.0)))
    q0 = 1.0 / max(s_m_star - 0.5 * log_n, 1e-18)

    h_out = np.empty((n_win, n_rois), dtype=np.float64)
    c_out = np.empty((n_win, n_rois), dtype=np.float64)

    for w in range(n_win):
        x = windows[w].astype(np.float64)
        emb = np.stack([x[:, k * delay : k * delay + n_pat] for k in range(order)], axis=-1)
        ord_pat = np.argsort(emb, axis=-1, kind="mergesort")
        hashes = np.tensordot(ord_pat, weights, axes=([-1], [0])).astype(np.int32)
        codes = sort_ord[np.searchsorted(perm_hashes_sorted, hashes)]
        for r in range(n_rois):
            counts = np.bincount(codes[r], minlength=n_perm).astype(np.float64)
            p = counts / float(n_pat)
            mask = p > 0.0
            s_p = -float(np.sum(p[mask] * np.log(p[mask])))
            h_val = s_p / log_n
            m_mix = 0.5 * (p + p_u)
            s_mix = -float(np.sum(m_mix * np.log(np.maximum(m_mix, 1e-30))))
            js = max(0.0, s_mix - 0.5 * s_p - 0.5 * log_n)
            c_val = q0 * js * h_val
            h_out[w, r] = min(1.0, max(0.0, h_val))
            c_out[w, r] = min(1.0, max(0.0, c_val))

    ddof = 1 if n_win > 1 else 0
    return {
        "order": int(order),
        "delay": int(delay),
        "n_windows": int(n_win),
        "win_times": win_times,
        "h_pe_windows": h_out.astype(np.float32),
        "c_mpr_windows": c_out.astype(np.float32),
        "h_pe_mean": np.mean(h_out, axis=0).astype(np.float64),
        "h_pe_std": np.std(h_out, axis=0, ddof=ddof).astype(np.float64),
        "c_mpr_mean": np.mean(c_out, axis=0).astype(np.float64),
        "c_mpr_std": np.std(c_out, axis=0, ddof=ddof).astype(np.float64),
    }


def compute_subject_state_nonlinear(
    roi_data: np.ndarray,
    sfreq: float,
    intervals: list[tuple[float, float]],
    win_sec: float = 4.0,
    overlap: float = 0.5,
    order: int = 4,
    delay: int = 2,
    morlet_scale_norm: str = "octave",
    morlet_freqs: tuple[float, ...] = DEFAULT_MORLET_FREQS,
) -> dict[str, np.ndarray]:
    """Считает все 4 нелинейные метрики Россо для одного испытуемого и состояния."""
    morlet = compute_rosso_wavelet_entropy(
        roi_data,
        sfreq,
        intervals=intervals,
        method="morlet",
        win_sec=win_sec,
        overlap=overlap,
        scale_norm=morlet_scale_norm,
        morlet_freqs=morlet_freqs,
    )
    dyadic = compute_rosso_wavelet_entropy(
        roi_data, sfreq, intervals=intervals, method="dyadic", win_sec=win_sec, overlap=overlap
    )
    plane = compute_entropy_complexity_plane(
        roi_data, sfreq, intervals=intervals, order=order, delay=delay, win_sec=win_sec, overlap=overlap
    )
    return {
        "h_ws_morlet": morlet["mean"],
        "h_ws_dyadic": dyadic["mean"],
        "h_pe": plane["h_pe_mean"],
        "c_mpr": plane["c_mpr_mean"],
        "n_windows": np.array(morlet["n_windows"], dtype=np.int32),
    }