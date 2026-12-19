from __future__ import annotations

import concurrent.futures
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.signal.windows import dpss

from src.analysis.group_comparison import BAND_SPECS
from src.analysis.nonlinear import compute_subject_state_nonlinear
from src.connectivity.static_graphs import extract_clean_windows, parse_boundary_times

STATE_EC = 0
STATE_EO = 1
NL_FEATURE_IDS: tuple[str, ...] = ("h_ws_morlet", "h_ws_dyadic", "h_pe", "c_mpr")


def _resolve_npy_path(root: Path, manifest_path: Path, rel_path: str) -> Path:
    candidates = [
        root / rel_path,
        manifest_path.parent / rel_path,
        manifest_path.parent / Path(rel_path).name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _edges_to_strength_2d(
    edges_b_e: np.ndarray,
    n_roi: int,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> np.ndarray:
    n_b = int(edges_b_e.shape[0])
    mat = np.zeros((n_b, n_roi, n_roi), dtype=np.float64)
    mat[:, triu_i, triu_j] = edges_b_e
    mat[:, triu_j, triu_i] = edges_b_e
    return np.sum(mat, axis=2) / float(max(n_roi - 1, 1))


def _build_mt_cache(
    sfreq: float,
    win_sec: float,
    half_bw: float,
    freq_stride_hz: float,
    bands: list[dict[str, Any]],
) -> dict[str, Any]:
    win_samples = max(32, int(round(float(win_sec) * float(sfreq))))
    nw = float(win_sec) * float(half_bw)
    k_tapers = int(math.floor(2.0 * nw - 1.0))
    if k_tapers < 2:
        raise ValueError(f"Слишком мало DPSS-тейперов (NW={nw}, K={k_tapers}). Увеличь win_sec или half_bw.")

    tapers = dpss(win_samples, NW=nw, Kmax=k_tapers, return_ratios=False).astype(np.float64)
    freqs = np.fft.rfftfreq(win_samples, d=1.0 / float(sfreq))
    df = float(sfreq) / float(win_samples)
    stride = max(1, int(round(float(freq_stride_hz) / df)))

    min_f = min(float(b["fmin"]) for b in bands)
    max_f = max(float(b["fmax"]) for b in bands)
    f_all_idx = np.where((freqs >= min_f) & (freqs <= max_f))[0]
    if f_all_idx.size == 0:
        raise ValueError(f"Нет частотных бинов в [{min_f}, {max_f}] Гц.")

    f_indices = f_all_idx[::stride]
    freqs_sel = freqs[f_indices]
    band_masks: list[np.ndarray] = []
    for b in bands:
        bm = (freqs_sel >= float(b["fmin"])) & (freqs_sel <= float(b["fmax"]))
        if not np.any(bm):
            nearest = int(np.argmin(np.abs(freqs_sel - 0.5 * (float(b["fmin"]) + float(b["fmax"])))))
            bm[nearest] = True
        band_masks.append(bm)

    return {
        "win_samples": win_samples,
        "tapers": tapers,
        "k_tapers": k_tapers,
        "f_indices": f_indices,
        "freqs_sel": freqs_sel,
        "band_masks": band_masks,
    }


def _extract_state_windows_with_blocks(
    n_samples: int,
    sfreq: float,
    raw_intervals: list[list[float]] | list[tuple[float, float]],
    win_sec: float,
    overlap: float,
    boundary_times: list[float],
    boundary_pad_sec: float,
) -> tuple[list[tuple[int, int]], np.ndarray, int]:
    win_samples = max(32, int(round(float(win_sec) * float(sfreq))))
    step_samples = max(4, int(round(win_samples * (1.0 - float(overlap)))))

    all_wins: list[tuple[int, int]] = []
    block_ids: list[int] = []
    total_dropped = 0
    cur_block = -1

    for seg in raw_intervals or []:
        t0, t1 = float(seg[0]), float(seg[1])
        if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
            continue
        wins, n_drop = extract_clean_windows(
            n_samples=n_samples,
            sfreq=sfreq,
            intervals=[(t0, t1)],
            win_sec=win_sec,
            overlap=overlap,
            boundary_times=boundary_times,
            boundary_pad_sec=boundary_pad_sec,
        )
        total_dropped += int(n_drop)
        if not wins:
            continue
        prev_pos: int | None = None
        for i0, i1 in wins:
            if prev_pos is None or (i0 - prev_pos) != step_samples:
                cur_block += 1
            all_wins.append((i0, i1))
            block_ids.append(cur_block)
            prev_pos = i0

    return all_wins, np.asarray(block_ids, dtype=np.int32), total_dropped


def compute_multitaper_snapshots(
    roi_data: np.ndarray,
    sfreq: float,
    windows: list[tuple[int, int]],
    mt_cfg: dict[str, Any],
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    scale_rms: float,
    out_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_snaps = len(windows)
    n_roi = int(roi_data.shape[0])
    n_edges = int(triu_i.size)
    band_masks = mt_cfg["band_masks"]
    n_bands = len(band_masks)
    tapers = mt_cfg["tapers"]
    f_indices = mt_cfg["f_indices"]
    n_f = int(f_indices.size)
    win_samples = int(mt_cfg["win_samples"])

    inv_scale = 1.0 / max(float(scale_rms), 1e-12)
    log_scale2 = 2.0 * math.log(max(float(scale_rms), 1e-12))

    dwpli_out = np.empty((n_snaps, n_bands, n_edges), dtype=out_dtype)
    log_psd_out = np.empty((n_snaps, n_bands, n_roi), dtype=np.float32)
    log_rms_out = np.empty(n_snaps, dtype=np.float32)
    dw_f = np.empty((n_f, n_edges), dtype=np.float64)

    for s_idx, (i0, i1) in enumerate(windows):
        if (i1 - i0) != win_samples:
            raise ValueError(f"Ожидалась длина окна {win_samples}, получено {i1 - i0}.")
        raw_seg = roi_data[:, i0:i1].astype(np.float64, copy=False)
        win_rms = max(float(np.sqrt(np.mean(raw_seg * raw_seg))), 1e-12)
        log_rms_out[s_idx] = float(math.log(win_rms))

        seg = raw_seg * inv_scale
        seg = seg - np.mean(seg, axis=1, keepdims=True)
        tapered = tapers[:, None, :] * seg[None, :, :]
        spec = np.fft.rfft(tapered, axis=2)[:, :, f_indices]  # (K, R, F)
        fr_all = spec.real.transpose(2, 0, 1)  # (F, K, R)
        fi_all = spec.imag.transpose(2, 0, 1)  # (F, K, R)
        psd_f = np.mean(fr_all * fr_all + fi_all * fi_all, axis=1)  # (F, R)

        for fi_idx in range(n_f):
            fr_k = fr_all[fi_idx]
            fi_k = fi_all[fi_idx]
            im = fi_k[:, triu_i] * fr_k[:, triu_j] - fr_k[:, triu_i] * fi_k[:, triu_j]
            s_im = im.sum(axis=0)
            s_abs = np.abs(im).sum(axis=0)
            s_sq = (im * im).sum(axis=0)
            num = s_im * s_im - s_sq
            den = s_abs * s_abs - s_sq
            dw = np.divide(num, den, out=np.zeros(n_edges, dtype=np.float64), where=den > 1e-30)
            dw_f[fi_idx] = np.clip(dw, -1.0, 1.0)

        for b_idx, bm in enumerate(band_masks):
            dw_b = np.mean(dw_f[bm], axis=0)
            dwpli_out[s_idx, b_idx] = dw_b.astype(out_dtype)
            psd_b = np.mean(psd_f[bm], axis=0)
            log_psd_out[s_idx, b_idx] = (np.log(np.maximum(psd_b, 1e-30)) + log_scale2).astype(np.float32)

    return dwpli_out, log_psd_out, log_rms_out


def _process_one_recording(task: dict[str, Any]) -> dict[str, Any]:
    npy_path = Path(task["npy_path"])
    sfreq = float(task["sfreq"])
    win_sec = float(task["win_sec"])
    overlap = float(task["overlap"])
    half_bw = float(task["half_bw"])
    freq_stride_hz = float(task["freq_stride_hz"])
    boundary_pad_sec = float(task["boundary_pad_sec"])
    out_dtype = np.dtype(task["out_dtype"])
    bands = task["bands"]

    roi_data = np.load(npy_path)
    if roi_data.ndim != 2:
        raise ValueError(f"Некорректная форма массива {roi_data.shape} в {npy_path}")
    n_roi, n_samples = int(roi_data.shape[0]), int(roi_data.shape[1])
    triu_i, triu_j = np.triu_indices(n_roi, k=1)

    rms = max(float(np.sqrt(np.mean(roi_data.astype(np.float64) ** 2))), 1e-12)
    bounds = parse_boundary_times(task["warnings"])
    mt_cfg = _build_mt_cache(sfreq, win_sec, half_bw, freq_stride_hz, bands)

    ec_wins, ec_blk, ec_drop = _extract_state_windows_with_blocks(
        n_samples, sfreq, task["ec_intervals"], win_sec, overlap, bounds, boundary_pad_sec
    )
    eo_wins, eo_blk, eo_drop = _extract_state_windows_with_blocks(
        n_samples, sfreq, task["eo_intervals"], win_sec, overlap, bounds, boundary_pad_sec
    )
    if len(ec_wins) < 1 or len(eo_wins) < 1:
        raise ValueError(
            f"{task['subject_id']} ({task['condition']}): мало окон EC={len(ec_wins)}, EO={len(eo_wins)}."
        )

    dw_ec, psd_ec, lrms_ec = compute_multitaper_snapshots(
        roi_data, sfreq, ec_wins, mt_cfg, triu_i, triu_j, rms, out_dtype
    )
    dw_eo, psd_eo, lrms_eo = compute_multitaper_snapshots(
        roi_data, sfreq, eo_wins, mt_cfg, triu_i, triu_j, rms, out_dtype
    )

    # Смещаем EO-блоки после EC-блоков внутри записи
    eo_blk_shifted = eo_blk + (int(ec_blk.max()) + 1)

    dw_rec_mean = np.stack(
        [
            np.mean(dw_ec.astype(np.float64), axis=0),
            np.mean(dw_eo.astype(np.float64), axis=0),
        ],
        axis=0,
    ).astype(np.float32)  # (2, B, E)
    psd_rec_mean = np.stack(
        [
            np.mean(psd_ec.astype(np.float64), axis=0),
            np.mean(psd_eo.astype(np.float64), axis=0),
        ],
        axis=0,
    ).astype(np.float32)  # (2, B, R)
    str_rec_mean = np.stack(
        [
            _edges_to_strength_2d(dw_rec_mean[0], n_roi, triu_i, triu_j),
            _edges_to_strength_2d(dw_rec_mean[1], n_roi, triu_i, triu_j),
        ],
        axis=0,
    ).astype(np.float32)  # (2, B, R)

    ec_iv_tuples = [(float(a), float(b)) for a, b in (task["ec_intervals"] or []) if float(b) > float(a)]
    eo_iv_tuples = [(float(a), float(b)) for a, b in (task["eo_intervals"] or []) if float(b) > float(a)]
    nl_ec = compute_subject_state_nonlinear(roi_data, sfreq, ec_iv_tuples, win_sec=4.0, overlap=0.5)
    nl_eo = compute_subject_state_nonlinear(roi_data, sfreq, eo_iv_tuples, win_sec=4.0, overlap=0.5)
    nl_rec_mean = np.stack(
        [
            np.stack([nl_ec[k] for k in NL_FEATURE_IDS], axis=0),
            np.stack([nl_eo[k] for k in NL_FEATURE_IDS], axis=0),
        ],
        axis=0,
    ).astype(np.float32)  # (2, 4, R)

    t0_ec = np.asarray([w[0] / sfreq for w in ec_wins], dtype=np.float32)
    t0_eo = np.asarray([w[0] / sfreq for w in eo_wins], dtype=np.float32)

    return {
        "s_idx": int(task["s_idx"]),
        "c_idx": int(task["c_idx"]),
        "subject_id": task["subject_id"],
        "condition": task["condition"],
        "dwpli": np.concatenate([dw_ec, dw_eo], axis=0),
        "log_psd": np.concatenate([psd_ec, psd_eo], axis=0),
        "state": np.concatenate(
            [
                np.full(len(ec_wins), STATE_EC, dtype=np.int8),
                np.full(len(eo_wins), STATE_EO, dtype=np.int8),
            ]
        ),
        "block_id": np.concatenate([ec_blk, eo_blk_shifted]),
        "t0_sec": np.concatenate([t0_ec, t0_eo]),
        "log_rms_win": np.concatenate([lrms_ec, lrms_eo]),
        "dw_rec_mean": dw_rec_mean,
        "psd_rec_mean": psd_rec_mean,
        "str_rec_mean": str_rec_mean,
        "nl_rec_mean": nl_rec_mean,
        "qc": {
            "subject_id": task["subject_id"],
            "condition": task["condition"],
            "s_idx": int(task["s_idx"]),
            "c_idx": int(task["c_idx"]),
            "log_rms": float(math.log(rms)),
            "ica_excluded": float(task["ica_excluded"]),
            "duration_sec": float(task["duration_sec"]),
            "n_win_ec": int(len(ec_wins)),
            "n_win_eo": int(len(eo_wins)),
            "drop_ec": int(ec_drop),
            "drop_eo": int(eo_drop),
            "k_tapers": int(mt_cfg["k_tapers"]),
            "n_freq_bins": int(mt_cfg["f_indices"].size),
        },
    }


def extract_dynamic_dataset(
    manifest_path: Path,
    out_dir: Path,
    conditions: tuple[str, ...] = ("fon", "other", "own"),
    win_sec: float = 8.0,
    overlap: float = 0.5,
    half_bw: float = 1.0,
    freq_stride_hz: float = 0.5,
    boundary_pad_sec: float = 0.5,
    out_dtype: str = "float32",
    workers: int = 4,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    root = manifest_path.resolve().parent.parent.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    roi_names = [str(r) for r in manifest["roi_names"]]
    n_roi = len(roi_names)
    triu_i, triu_j = np.triu_indices(n_roi, k=1)
    n_edges = int(triu_i.size)
    band_specs = list(BAND_SPECS)
    band_ids = [str(b["id"]) for b in band_specs]
    n_bands = len(band_specs)

    by_cond: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in conditions}
    for item in manifest["items"].values():
        c = str(item["condition"])
        if c in by_cond:
            by_cond[c][str(item["subject_id"])] = item

    common_subjects = sorted(set.intersection(*(set(by_cond[c].keys()) for c in conditions)))
    if not common_subjects:
        raise ValueError(f"Нет общих испытуемых для условий {conditions}.")

    tasks: list[dict[str, Any]] = []
    for c_idx, cond in enumerate(conditions):
        for s_idx, sid in enumerate(common_subjects):
            item = by_cond[cond][sid]
            prep = item.get("preprocess") or {}
            excl = prep.get("excluded_components") or []
            npy_path = _resolve_npy_path(root, manifest_path, str(item["npy_file"]))
            tasks.append(
                {
                    "s_idx": s_idx,
                    "c_idx": c_idx,
                    "subject_id": sid,
                    "condition": cond,
                    "npy_path": str(npy_path),
                    "sfreq": float(item["sfreq"]),
                    "duration_sec": float(item.get("duration_sec", 0.0)),
                    "ica_excluded": float(len(excl)),
                    "ec_intervals": item["ec_intervals"],
                    "eo_intervals": item["eo_intervals"],
                    "warnings": item.get("warnings") or [],
                    "win_sec": float(win_sec),
                    "overlap": float(overlap),
                    "half_bw": float(half_bw),
                    "freq_stride_hz": float(freq_stride_hz),
                    "boundary_pad_sec": float(boundary_pad_sec),
                    "out_dtype": out_dtype,
                    "bands": band_specs,
                }
            )

    n_subj = len(common_subjects)
    n_cond = len(conditions)
    n_workers = max(1, min(int(workers), os.cpu_count() or 1, len(tasks)))
    step_sec = float(win_sec) * (1.0 - float(overlap))
    print(
        f"Извлечение A(t) multitaper dwPLI | N={n_subj}, задач={len(tasks)}, "
        f"win={win_sec:.1f}s, step={step_sec:.1f}s, ±{half_bw:.1f}Hz, "
        f"f_stride={freq_stride_hz:.2f}Hz, dtype={out_dtype}, workers={n_workers}"
    )

    results_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    if n_workers == 1:
        for i, task in enumerate(tasks, 1):
            r = _process_one_recording(task)
            results_by_key[(r["s_idx"], r["c_idx"])] = r
            q = r["qc"]
            msg = (
                f"[{i}/{len(tasks)}] {q['subject_id']} ({q['condition']}): "
                f"EC={q['n_win_ec']}, EO={q['n_win_eo']}"
            )
            if progress_cb is not None:
                progress_cb(i, len(tasks), msg)
            if i % 10 == 0 or i == len(tasks):
                print(f"  {msg}")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_process_one_recording, t) for t in tasks]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results_by_key[(r["s_idx"], r["c_idx"])] = r
                q = r["qc"]
                msg = (
                    f"[{i}/{len(tasks)}] {q['subject_id']} ({q['condition']}): "
                    f"EC={q['n_win_ec']}, EO={q['n_win_eo']}"
                )
                if progress_cb is not None:
                    progress_cb(i, len(tasks), msg)
                if i % 10 == 0 or i == len(tasks):
                    print(f"  {msg}")

    dw_chunks, psd_chunks, state_chunks, blk_chunks, t0_chunks, lrms_chunks = [], [], [], [], [], []
    subj_chunks, cond_chunks = [], []
    rec_dwpli_mean = np.empty((n_subj, n_cond, 2, n_bands, n_edges), dtype=np.float32)
    rec_psd_mean = np.empty((n_subj, n_cond, 2, n_bands, n_roi), dtype=np.float32)
    rec_strength_mean = np.empty((n_subj, n_cond, 2, n_bands, n_roi), dtype=np.float32)
    rec_nl_mean = np.empty((n_subj, n_cond, 2, len(NL_FEATURE_IDS), n_roi), dtype=np.float32)
    qc_rows: list[dict[str, Any]] = []
    block_offset = 0

    for c_idx in range(n_cond):
        for s_idx in range(n_subj):
            r = results_by_key[(s_idx, c_idx)]
            n_s = int(r["dwpli"].shape[0])
            dw_chunks.append(r["dwpli"])
            psd_chunks.append(r["log_psd"])
            state_chunks.append(r["state"])
            blk_chunks.append(r["block_id"] + block_offset)
            block_offset = int(blk_chunks[-1].max()) + 1
            t0_chunks.append(r["t0_sec"])
            lrms_chunks.append(r["log_rms_win"])
            subj_chunks.append(np.full(n_s, s_idx, dtype=np.int16))
            cond_chunks.append(np.full(n_s, c_idx, dtype=np.int8))
            rec_dwpli_mean[s_idx, c_idx] = r["dw_rec_mean"]
            rec_psd_mean[s_idx, c_idx] = r["psd_rec_mean"]
            rec_strength_mean[s_idx, c_idx] = r["str_rec_mean"]
            rec_nl_mean[s_idx, c_idx] = r["nl_rec_mean"]
            qc_rows.append(r["qc"])

    out_dir.mkdir(parents=True, exist_ok=True)
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(out_dir / "recording_qc.csv", index=False)

    params = {
        "win_sec": float(win_sec),
        "overlap": float(overlap),
        "step_sec": float(step_sec),
        "half_bw": float(half_bw),
        "k_tapers": int(qc_df["k_tapers"].iloc[0]),
        "n_freq_bins": int(qc_df["n_freq_bins"].iloc[0]),
        "freq_stride_hz": float(freq_stride_hz),
        "boundary_pad_sec": float(boundary_pad_sec),
        "out_dtype": out_dtype,
        "nl_features": list(NL_FEATURE_IDS),
    }
    npz_path = out_dir / "dynamic_dwpli.npz"
    np.savez(
        npz_path,
        dwpli=np.concatenate(dw_chunks, axis=0),
        log_psd=np.concatenate(psd_chunks, axis=0),
        snap_subj_idx=np.concatenate(subj_chunks, axis=0),
        snap_cond_idx=np.concatenate(cond_chunks, axis=0),
        snap_state=np.concatenate(state_chunks, axis=0),
        snap_block_id=np.concatenate(blk_chunks, axis=0),
        snap_t0_sec=np.concatenate(t0_chunks, axis=0),
        snap_log_rms=np.concatenate(lrms_chunks, axis=0),
        rec_dwpli_mean=rec_dwpli_mean,
        rec_psd_mean=rec_psd_mean,
        rec_strength_mean=rec_strength_mean,
        rec_nl_mean=rec_nl_mean,
        subjects=np.asarray(common_subjects, dtype=str),
        conditions=np.asarray(conditions, dtype=str),
        band_ids=np.asarray(band_ids, dtype=str),
        nl_ids=np.asarray(NL_FEATURE_IDS, dtype=str),
        roi_names=np.asarray(roi_names, dtype=str),
        triu_i=triu_i.astype(np.int16),
        triu_j=triu_j.astype(np.int16),
        params_json=np.asarray(json.dumps(params, ensure_ascii=False)),
    )
    print(
        f"Сохранено: {npz_path} ({npz_path.stat().st_size / 1e6:.1f} МБ) | "
        f"всего снэпшотов={sum(len(c) for c in state_chunks)} | "
        f"EC min/med={int(qc_df['n_win_ec'].min())}/{int(qc_df['n_win_ec'].median())}, "
        f"EO min/med={int(qc_df['n_win_eo'].min())}/{int(qc_df['n_win_eo'].median())}, "
        f"drop={int(qc_df['drop_ec'].sum() + qc_df['drop_eo'].sum())}"
    )
    return npz_path


def compute_recording_ai_features(
    roi_data: np.ndarray,
    sfreq: float,
    band_names: list[str],
    intervals: list[tuple[float, float]] | None = None,
    nl_names: list[str] | None = None,
    win_sec: float = 8.0,
    overlap: float = 0.5,
    half_bw: float = 1.0,
    freq_stride_hz: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Считает multitaper dwPLI, log-PSD и нелинейные признаки Россо для одной открытой записи."""
    arr = np.asarray(roi_data, dtype=np.float32)
    n_roi, n_samples = int(arr.shape[0]), int(arr.shape[1])
    triu_i, triu_j = np.triu_indices(n_roi, k=1)

    if not intervals:
        use_intervals = [(0.0, float(n_samples) / float(sfreq))]
    else:
        use_intervals = [(float(a), float(b)) for a, b in intervals if float(b) > float(a)]

    band_map = {str(b["id"]): b for b in BAND_SPECS}
    selected_bands = [band_map[b] for b in band_names]

    windows: list[tuple[int, int]] = []
    chosen_win = float(win_sec)
    for cur_win in (float(win_sec), 4.0, 2.0):
        windows, _ = extract_clean_windows(
            n_samples=n_samples,
            sfreq=sfreq,
            intervals=use_intervals,
            win_sec=cur_win,
            overlap=overlap,
        )
        if len(windows) >= 1:
            chosen_win = cur_win
            break

    if not windows:
        raise ValueError("Слишком короткая запись или интервал для извлечения признаков ИИ.")

    rms = max(float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))), 1e-12)
    mt_cfg = _build_mt_cache(sfreq, chosen_win, half_bw, freq_stride_hz, selected_bands)
    dw_snaps, psd_snaps, _ = compute_multitaper_snapshots(
        arr, sfreq, windows, mt_cfg, triu_i, triu_j, rms, np.dtype("float32")
    )
    dw_mean = np.mean(dw_snaps.astype(np.float64), axis=0).astype(np.float32)
    psd_mean = np.mean(psd_snaps.astype(np.float64), axis=0).astype(np.float32)

    nl_out: np.ndarray | None = None
    if nl_names:
        nl_res = compute_subject_state_nonlinear(
            arr, sfreq, use_intervals, win_sec=min(4.0, chosen_win), overlap=0.5
        )
        nl_out = np.stack([nl_res[k] for k in nl_names], axis=0).astype(np.float32)

    return dw_mean, psd_mean, nl_out