from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.analysis.deconfounding import (
    DEFAULT_TECH_COVARIATES,
    PROCEDURAL_COVARIATES,
    add_within_subject_covariates,
    audit_covariate_balance,
    build_technical_covariates,
    compute_icc_3_1,
    fit_condition_mixed_effects,
    load_external_covariates_csv,
    residualize_covariates,
)
from src.analysis.group_comparison import (
    BAND_SPECS,
    _trim_intervals,
    compute_subject_state_band_power,
    fdr_bh,
    inspect_roi_qc,
)
from src.analysis.nonlinear import compute_subject_state_nonlinear
from src.viz.i18n import translate_roi_name

NONLINEAR_SPECS: list[dict[str, str]] = [
    {"id": "h_ws_morlet", "label_ru": "Вейвлет-энтропия Россо (Morlet)", "label_en": "Rosso Wavelet Entropy (Morlet)"},
    {"id": "h_ws_dyadic", "label_ru": "Вейвлет-энтропия Россо (Октавные)", "label_en": "Rosso Wavelet Entropy (Dyadic)"},
    {"id": "h_pe", "label_ru": "Перестановочная энтропия (H_PE)", "label_en": "Permutation Entropy (H_PE)"},
    {"id": "c_mpr", "label_ru": "Сложность MPR (C_MPR)", "label_en": "MPR Complexity (C_MPR)"},
]

POSTERIOR_KEYWORDS: tuple[str, ...] = (
    "precuneus",
    "superiorparietal",
    "cuneus",
    "lingual",
    "pericalcarine",
    "lateraloccipital",
    "isthmuscingulate",
)


def load_multicondition_features(
    manifest_path: str | Path,
    conditions: tuple[str, ...] = ("fon", "other", "own"),
    project_root: str | Path | None = None,
    win_sec_psd: float = 2.0,
    win_sec_nl: float = 4.0,
    overlap: float = 0.5,
    max_block_sec: float | None = None,
    morlet_scale_norm: str = "octave",
) -> dict[str, Any]:
    """
    Загружает общих испытуемых во всех указанных условиях и вычисляет:
      - спектральную мощность (7 диапазонов × 68 ROI) для EC и EO;
      - 4 нелинейные метрики Россо (× 68 ROI) для EC и EO;
      - таблицу технических ковариат для каждого наблюдения (N × C).
    """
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
    for key, meta in items.items():
        c = str(meta.get("condition", "")).lower()
        if c in by_cond:
            sid = str(meta["subject_id"])
            by_cond[c][sid] = meta

    common_subjects = sorted(set.intersection(*(set(by_cond[c].keys()) for c in cond_list)))
    if len(common_subjects) < 3:
        raise ValueError(f"Слишком мало общих испытуемых между {cond_list}: {common_subjects}")

    n_subj = len(common_subjects)
    n_cond = len(cond_list)
    n_bands = len(BAND_SPECS)
    n_nl = len(NONLINEAR_SPECS)

    first_meta = by_cond[cond_list[0]][common_subjects[0]]
    first_npy = Path(first_meta["npy_file"])
    first_npy = first_npy if first_npy.is_absolute() else (root / first_npy)
    n_rois = int(np.load(first_npy, mmap_mode="r").shape[0])
    if not roi_names:
        roi_names = [f"ROI_{i + 1}" for i in range(n_rois)]

    power_ec = np.zeros((n_subj, n_cond, n_bands, n_rois), dtype=np.float64)
    power_eo = np.zeros((n_subj, n_cond, n_bands, n_rois), dtype=np.float64)
    nl_ec = np.zeros((n_subj, n_cond, n_nl, n_rois), dtype=np.float64)
    nl_eo = np.zeros((n_subj, n_cond, n_nl, n_rois), dtype=np.float64)
    long_records: list[dict[str, Any]] = []

    for s_idx, sid in enumerate(common_subjects):
        for c_idx, cond in enumerate(cond_list):
            meta = by_cond[cond][sid]
            npy_rel = Path(meta["npy_file"])
            npy_path = npy_rel if npy_rel.is_absolute() else (root / npy_rel)
            roi_data = np.asarray(np.load(npy_path), dtype=np.float32)
            sfreq = float(meta["sfreq"])
            ec_ints = _trim_intervals(meta.get("ec_intervals", []), max_block_sec)
            eo_ints = _trim_intervals(meta.get("eo_intervals", []), max_block_sec)
            qc = inspect_roi_qc(roi_data)

            p_ec, n_win_ec = compute_subject_state_band_power(
                roi_data, sfreq, ec_ints, bands=BAND_SPECS, win_sec=win_sec_psd, overlap=overlap
            )
            p_eo, n_win_eo = compute_subject_state_band_power(
                roi_data, sfreq, eo_ints, bands=BAND_SPECS, win_sec=win_sec_psd, overlap=overlap
            )
            power_ec[s_idx, c_idx] = p_ec
            power_eo[s_idx, c_idx] = p_eo

            res_nl_ec = compute_subject_state_nonlinear(
                roi_data, sfreq, ec_ints, win_sec=win_sec_nl, overlap=overlap,
                morlet_scale_norm=morlet_scale_norm,
            )
            res_nl_eo = compute_subject_state_nonlinear(
                roi_data, sfreq, eo_ints, win_sec=win_sec_nl, overlap=overlap,
                morlet_scale_norm=morlet_scale_norm,
            )
            for m_idx, m_spec in enumerate(NONLINEAR_SPECS):
                mid = m_spec["id"]
                nl_ec[s_idx, c_idx, m_idx] = res_nl_ec[mid]
                nl_eo[s_idx, c_idx, m_idx] = res_nl_eo[mid]

            prep = meta.get("preprocess", {}) or {}
            long_records.append(
                {
                    "subject_id": sid,
                    "condition": cond,
                    "s_idx": s_idx,
                    "c_idx": c_idx,
                    "duration_sec": float(meta.get("duration_sec", roi_data.shape[1] / sfreq)),
                    "ec_sec": round(sum(t1 - t0 for t0, t1 in ec_ints), 2),
                    "eo_sec": round(sum(t1 - t0 for t0, t1 in eo_ints), 2),
                    "n_win_ec": n_win_ec,
                    "n_win_eo": n_win_eo,
                    "ica_excluded": len(prep.get("excluded_components", [])),
                    "preprocess": prep,
                    "qc": qc,
                }
            )

    cov_df = build_technical_covariates(long_records)
    cov_df["condition"] = [r["condition"] for r in long_records]

    return {
        "subjects": common_subjects,
        "conditions": cond_list,
        "roi_names": roi_names,
        "power_ec": power_ec,
        "power_eo": power_eo,
        "nl_ec": nl_ec,
        "nl_eo": nl_eo,
        "obs_df": cov_df,
    }


def _evaluate_nonlinear_ec_eo(bundle: dict[str, Any], lang: str = "ru") -> list[dict[str, Any]]:
    conds = bundle["conditions"]
    roi_names = bundle["roi_names"]
    rows: list[dict[str, Any]] = []

    for c_idx, cond in enumerate(conds):
        for m_idx, spec in enumerate(NONLINEAR_SPECS):
            ec_mat = bundle["nl_ec"][:, c_idx, m_idx, :]  # (N, 68)
            eo_mat = bundle["nl_eo"][:, c_idx, m_idx, :]
            diffs = ec_mat - eo_mat
            t_vals, p_vals = stats.ttest_rel(ec_mat, eo_mat, axis=0)
            t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
            p_vals = np.nan_to_num(p_vals, nan=1.0, posinf=1.0, neginf=1.0)
            q_vals = fdr_bh(p_vals)

            best_idx = int(np.argmax(np.abs(t_vals)))
            rows.append(
                {
                    "condition": cond,
                    "metric_id": spec["id"],
                    "metric_label": spec["label_ru" if lang == "ru" else "label_en"],
                    "mean_ec": float(np.mean(ec_mat)),
                    "mean_eo": float(np.mean(eo_mat)),
                    "mean_diff_ec_minus_eo": float(np.mean(diffs)),
                    "n_sig_fdr": int(np.sum(q_vals < 0.05)),
                    "n_ec_lt_eo_sig": int(np.sum((q_vals < 0.05) & (t_vals < 0))),
                    "n_ec_gt_eo_sig": int(np.sum((q_vals < 0.05) & (t_vals > 0))),
                    "top_roi": translate_roi_name(roi_names[best_idx], lang=lang),
                    "top_roi_raw": roi_names[best_idx],
                    "top_t": float(t_vals[best_idx]),
                    "top_q": float(q_vals[best_idx]),
                    "n_agree_top": int(np.sum(diffs[:, best_idx] < 0)) if t_vals[best_idx] < 0 else int(np.sum(diffs[:, best_idx] > 0)),
                }
            )
    return rows


def _loso_lmm_check(
    df_roi: pd.DataFrame,
    cov_cols: list[str],
    reference: str,
    full_contrasts: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Leave-One-Subject-Out: проверяет, не держится ли эффект на одном испытуемом."""
    subjects = sorted(df_roi["subject_id"].astype(str).unique().tolist())
    sig_signs = {
        k: (1 if v["estimate"] >= 0.0 else -1)
        for k, v in full_contrasts.items()
        if v["p"] < 0.05
    }
    min_f = float("inf")
    max_p = 0.0
    worst_subj = ""
    sign_flip = False

    for sid in subjects:
        sub = df_roi.loc[df_roi["subject_id"].astype(str) != sid]
        fit = fit_condition_mixed_effects(
            sub, value_col="val", covariate_cols=cov_cols, reference=reference
        )
        if fit["p_omnibus"] >= max_p:
            max_p = float(fit["p_omnibus"])
            worst_subj = sid
        if fit["f_stat"] < min_f:
            min_f = float(fit["f_stat"])
        for k, orig_s in sig_signs.items():
            est = fit["contrasts"].get(k, {}).get("estimate", 0.0)
            if (1 if est >= 0.0 else -1) != orig_s:
                sign_flip = True

    return {
        "loso_min_f": float(min_f if np.isfinite(min_f) else 0.0),
        "loso_max_p": float(max_p),
        "loso_worst_subj": worst_subj,
        "loso_sign_flip": bool(sign_flip),
    }


def _classify_roi_verdict(
    raw_p: float,
    proc_p: float,
    clean_p: float,
    clean_q: float,
    raw_f: float,
    proc_f: float,
    clean_f: float,
    max_pair_agree: float,
    loso_max_p: float,
    loso_sign_flip: bool,
    cov_effects: dict[str, dict[str, float]],
    log_rms_key: str = "log_rms_within",
) -> str:
    min_cov_p = min((v["p"] for v in cov_effects.values()), default=1.0)
    rms_p = cov_effects.get(log_rms_key, {}).get("p", 1.0)

    if raw_p < 0.01 and proc_p < 0.05 and clean_f < 0.7 * proc_f and rms_p < 0.01:
        return "RMS_ATTENUATED"
    if clean_p < 0.05 and raw_p >= 0.05 and min_cov_p < 0.01:
        return "COV_DRIVEN"
    if clean_p < 0.05 and raw_p < 0.05 and clean_f >= 1.5 * proc_f and rms_p < 0.01:
        return "COV_AMPLIFIED"
    if loso_sign_flip or (np.isfinite(loso_max_p) and loso_max_p >= 0.05):
        return "OUTLIER_SENSITIVE"
    if (clean_q < 0.05 or max(raw_p, proc_p, clean_p) < 0.01) and max_pair_agree >= 0.8:
        return "ROBUST"
    return "BORDERLINE"


def _run_lmm_suite(
    bundle: dict[str, Any],
    deconfound_method: str = "within_1stage",
    ridge_alpha: float = 1.0,
    cov_cols: list[str] | None = None,
    external_cov_df: pd.DataFrame | None = None,
    lang: str = "ru",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Запускает одношаговую смешанную модель (REML) в трёх режимах:
      - raw:   val ~ condition + (1 | subject)
      - proc:  val ~ condition + ica_excluded_within + seg_dur_within + (1 | subject)
      - clean: val ~ condition + log_rms_within + ica_excluded_within + seg_dur_within + (1 | subject)
    Возвращает: (summary_rows, roi_rows_raw, roi_rows_proc, roi_rows_clean).
    """
    del ridge_alpha, external_cov_df  # статичные межсубъектные факторы уже поглощаются (1 | subject)
    subjects = bundle["subjects"]
    conds = bundle["conditions"]
    roi_names = bundle["roi_names"]
    obs_df = bundle["obs_df"].reset_index(drop=True)
    n_subj, n_cond, n_rois = len(subjects), len(conds), len(roi_names)
    ref = "fon" if "fon" in conds else conds[0]

    df_meta = pd.DataFrame(
        {
            "subject_id": np.repeat(subjects, n_cond),
            "condition": np.tile(conds, n_subj),
        }
    )
    # Критическая защита от тихого сдвига строк между таблицей ковариат и тензором (N, C, 68)
    if not (
        np.array_equal(obs_df["subject_id"].astype(str).to_numpy(), df_meta["subject_id"].astype(str).to_numpy())
        and np.array_equal(obs_df["condition"].astype(str).to_numpy(), df_meta["condition"].astype(str).to_numpy())
    ):
        raise ValueError("Порядок строк obs_df не совпадает с (subject_id × condition) тензора признаков.")

    base_covs = list(cov_cols) if cov_cols is not None else list(DEFAULT_TECH_COVARIATES)
    for extra in ("ec_sec", "eo_sec", "duration_sec"):
        if extra in obs_df.columns and extra not in base_covs:
            base_covs.append(extra)
    obs_w, _ = add_within_subject_covariates(obs_df, base_covs, subject_col="subject_id")

    metrics_list: list[tuple[str, str, np.ndarray]] = []
    for b_idx, b in enumerate(BAND_SPECS):
        bid = str(b["id"])
        lbl = str(b["label_ru" if lang == "ru" else "label_en"])
        metrics_list.append((f"power_{bid}", f"Мощность: {lbl}", bundle["power_ec"][:, :, b_idx, :]))
        metrics_list.append((f"power_{bid}", f"Мощность: {lbl}", bundle["power_eo"][:, :, b_idx, :]))
        metrics_list.append((f"power_{bid}", f"Мощность: {lbl}", bundle["power_ec"][:, :, b_idx, :] - bundle["power_eo"][:, :, b_idx, :]))

    states_seq = ("EC", "EO", "EC-EO")
    items_to_test: list[tuple[str, str, str, np.ndarray]] = []
    for idx_flat, (mid, mlabel, cube) in enumerate(metrics_list):
        items_to_test.append((mid, mlabel, states_seq[idx_flat % 3], cube))

    for m_idx, spec in enumerate(NONLINEAR_SPECS):
        mid = spec["id"]
        mlabel = spec["label_ru" if lang == "ru" else "label_en"]
        ec_c = bundle["nl_ec"][:, :, m_idx, :]
        eo_c = bundle["nl_eo"][:, :, m_idx, :]
        items_to_test.append((mid, mlabel, "EC", ec_c))
        items_to_test.append((mid, mlabel, "EO", eo_c))
        items_to_test.append((mid, mlabel, "EC-EO", ec_c - eo_c))

    use_cov = deconfound_method.lower() != "none"
    cond_to_idx = {c: i for i, c in enumerate(conds)}

    summary_rows: list[dict[str, Any]] = []
    roi_rows_raw: list[dict[str, Any]] = []
    roi_rows_proc: list[dict[str, Any]] = []
    roi_rows_clean: list[dict[str, Any]] = []

    for mid, mlabel, state_name, cube in items_to_test:
        if state_name == "EC" and "ec_sec_within" in obs_w.columns:
            seg_col = "ec_sec_within"
        elif state_name == "EO" and "eo_sec_within" in obs_w.columns:
            seg_col = "eo_sec_within"
        else:
            seg_col = "duration_sec_within"

        proc_covs = [c for c in ("ica_excluded_within", seg_col) if use_cov and c in obs_w.columns]
        clean_covs = [c for c in ("log_rms_within", "ica_excluded_within", seg_col) if use_cov and c in obs_w.columns]
        X_flat = cube.reshape(n_subj * n_cond, n_rois)
        icc_vals = compute_icc_3_1(cube)

        mode_results: dict[str, dict[str, Any]] = {}
        for mode_label, c_list, target_list in (
            ("raw", [], roi_rows_raw),
            ("proc", proc_covs, roi_rows_proc),
            ("clean", clean_covs, roi_rows_clean),
        ):
            p_omni = np.ones(n_rois, dtype=np.float64)
            f_omni = np.zeros(n_rois, dtype=np.float64)
            sig2_arr = np.zeros(n_rois, dtype=np.float64)
            df2_val = 0
            fits_cache: list[dict[str, Any]] = []
            pair_p: dict[str, np.ndarray] = {}
            pair_est: dict[str, np.ndarray] = {}
            pair_t: dict[str, np.ndarray] = {}

            for r in range(n_rois):
                df_tmp = obs_w[["subject_id", "condition"] + c_list].copy()
                df_tmp["val"] = X_flat[:, r]
                fit = fit_condition_mixed_effects(df_tmp, value_col="val", covariate_cols=c_list, reference=ref)
                fits_cache.append(fit)
                f_omni[r] = fit["f_stat"]
                p_omni[r] = fit["p_omnibus"]
                sig2_arr[r] = fit["sigma2"]
                df2_val = int(fit["df2"])
                for c_key, c_val in fit["contrasts"].items():
                    if c_key not in pair_p:
                        pair_p[c_key] = np.ones(n_rois, dtype=np.float64)
                        pair_est[c_key] = np.zeros(n_rois, dtype=np.float64)
                        pair_t[c_key] = np.zeros(n_rois, dtype=np.float64)
                    pair_p[c_key][r] = c_val["p"]
                    pair_est[c_key][r] = c_val["estimate"]
                    pair_t[c_key][r] = c_val["t"]

            q_omni = fdr_bh(p_omni)
            pair_q = {k: fdr_bh(v) for k, v in pair_p.items()}
            mode_results[mode_label] = {
                "f": f_omni, "p": p_omni, "q": q_omni,
                "pair_p": pair_p, "pair_q": pair_q, "pair_est": pair_est, "pair_t": pair_t,
                "sigma2": sig2_arr, "df2": df2_val, "fits": fits_cache, "covs": c_list,
                "target": target_list,
            }

        # Формируем строки по зонам + диагностика LOSO для кандидатов (min p < 0.05)
        n_cov_driven = 0
        n_cov_amplified = 0
        n_rms_atten = 0
        n_outlier_sens = 0
        n_robust = 0

        for r in range(n_rois):
            sig_raw = float(mode_results["raw"]["sigma2"][r])
            sig_cln = float(mode_results["clean"]["sigma2"][r])
            sig_ratio = sig_cln / max(sig_raw, 1e-24)

            # Сырое согласие знака по испытуемым отдельно для каждого режима
            agree_by_mode: dict[str, dict[str, int]] = {}
            for m_lbl in ("raw", "proc", "clean"):
                am: dict[str, int] = {}
                for c_key in mode_results[m_lbl]["pair_p"]:
                    c_hi, c_lo = c_key.split("-", 1)
                    diffs = cube[:, cond_to_idx[c_hi], r] - cube[:, cond_to_idx[c_lo], r]
                    est_sign = mode_results[m_lbl]["pair_est"][c_key][r]
                    am[c_key] = int(np.sum(diffs > 0.0)) if est_sign >= 0.0 else int(np.sum(diffs < 0.0))
                agree_by_mode[m_lbl] = am
            max_pair_agree = max((v / max(n_subj, 1) for v in agree_by_mode["clean"].values()), default=0.0)

            min_p_any = min(
                float(mode_results["raw"]["p"][r]),
                float(mode_results["proc"]["p"][r]),
                float(mode_results["clean"]["p"][r]),
            )
            loso = {"loso_min_f": np.nan, "loso_max_p": np.nan, "loso_worst_subj": "", "loso_sign_flip": False}
            verdict = "NS"
            if min_p_any < 0.05:
                cln_covs = mode_results["clean"]["covs"]
                df_roi = obs_w[["subject_id", "condition"] + cln_covs].copy()
                df_roi["val"] = X_flat[:, r]
                loso = _loso_lmm_check(df_roi, cln_covs, ref, mode_results["clean"]["fits"][r]["contrasts"])
                verdict = _classify_roi_verdict(
                    raw_p=float(mode_results["raw"]["p"][r]),
                    proc_p=float(mode_results["proc"]["p"][r]),
                    clean_p=float(mode_results["clean"]["p"][r]),
                    clean_q=float(mode_results["clean"]["q"][r]),
                    raw_f=float(mode_results["raw"]["f"][r]),
                    proc_f=float(mode_results["proc"]["f"][r]),
                    clean_f=float(mode_results["clean"]["f"][r]),
                    max_pair_agree=max_pair_agree,
                    loso_max_p=float(loso["loso_max_p"]),
                    loso_sign_flip=bool(loso["loso_sign_flip"]),
                    cov_effects=mode_results["clean"]["fits"][r]["covariate_effects"],
                )
                if verdict == "COV_DRIVEN":
                    n_cov_driven += 1
                elif verdict == "COV_AMPLIFIED":
                    n_cov_amplified += 1
                elif verdict == "RMS_ATTENUATED":
                    n_rms_atten += 1
                elif verdict == "OUTLIER_SENSITIVE":
                    n_outlier_sens += 1
                elif verdict == "ROBUST":
                    n_robust += 1

            for mode_label in ("raw", "proc", "clean"):
                mr = mode_results[mode_label]
                row_d: dict[str, Any] = {
                    "metric_id": mid,
                    "metric_label": mlabel,
                    "state": state_name,
                    "mode": mode_label,
                    "roi_idx": r,
                    "raw_name": roi_names[r],
                    "loc_name": translate_roi_name(roi_names[r], lang=lang),
                    "f_stat": float(mr["f"][r]),
                    "df2": int(mr["df2"]),
                    "p_omnibus": float(mr["p"][r]),
                    "q_omnibus": float(mr["q"][r]),
                    "sigma2": float(mr["sigma2"][r]),
                    "sigma2_ratio_vs_raw": float(sig_ratio) if mode_label == "clean" else float(mr["sigma2"][r] / max(sig_raw, 1e-24)),
                    "icc": float(icc_vals[r]),
                    "verdict": verdict,
                    "loso_min_f": loso["loso_min_f"] if mode_label == "clean" else np.nan,
                    "loso_max_p": loso["loso_max_p"] if mode_label == "clean" else np.nan,
                    "loso_worst_subj": loso["loso_worst_subj"] if mode_label == "clean" else "",
                    "loso_sign_flip": loso["loso_sign_flip"] if mode_label == "clean" else False,
                }
                for c_key in mr["pair_p"]:
                    row_d[f"est_{c_key}"] = float(mr["pair_est"][c_key][r])
                    row_d[f"t_{c_key}"] = float(mr["pair_t"][c_key][r])
                    row_d[f"p_{c_key}"] = float(mr["pair_p"][c_key][r])
                    row_d[f"q_{c_key}"] = float(mr["pair_q"][c_key][r])
                    row_d[f"agree_{c_key}"] = int(agree_by_mode[mode_label][c_key])
                for ck, cv in mr["fits"][r]["covariate_effects"].items():
                    row_d[f"cov_t_{ck}"] = float(cv["t"])
                    row_d[f"cov_p_{ck}"] = float(cv["p"])
                mr["target"].append(row_d)

        best_raw = int(np.argmax(mode_results["raw"]["f"]))
        best_cln = int(np.argmax(mode_results["clean"]["f"]))
        sig_ratios = mode_results["clean"]["sigma2"] / np.maximum(mode_results["raw"]["sigma2"], 1e-24)
        rec: dict[str, Any] = {
            "metric_id": mid,
            "metric_label": mlabel,
            "state": state_name,
            "raw_n_fdr": int(np.sum(mode_results["raw"]["q"] < 0.05)),
            "proc_n_fdr": int(np.sum(mode_results["proc"]["q"] < 0.05)),
            "clean_n_fdr": int(np.sum(mode_results["clean"]["q"] < 0.05)),
            "raw_n_p05": int(np.sum(mode_results["raw"]["p"] < 0.05)),
            "proc_n_p05": int(np.sum(mode_results["proc"]["p"] < 0.05)),
            "clean_n_p05": int(np.sum(mode_results["clean"]["p"] < 0.05)),
            "df_raw": int(mode_results["raw"]["df2"]),
            "df_proc": int(mode_results["proc"]["df2"]),
            "df_clean": int(mode_results["clean"]["df2"]),
            "raw_max_f": float(mode_results["raw"]["f"][best_raw]),
            "raw_top_roi": translate_roi_name(roi_names[best_raw], lang=lang),
            "clean_max_f": float(mode_results["clean"]["f"][best_cln]),
            "clean_top_roi": translate_roi_name(roi_names[best_cln], lang=lang),
            "mean_icc": float(np.mean(icc_vals)),
            "max_icc": float(np.max(icc_vals)),
            "mean_sigma2_ratio": float(np.mean(sig_ratios)),
            "n_robust": n_robust,
            "n_cov_driven": n_cov_driven,
            "n_cov_amplified": n_cov_amplified,
            "n_rms_attenuated": n_rms_atten,
            "n_outlier_sensitive": n_outlier_sens,
            "cov_used": ",".join(mode_results["clean"]["covs"]),
        }
        for c_key in mode_results["raw"]["pair_q"]:
            rec[f"raw_fdr_{c_key}"] = int(np.sum(mode_results["raw"]["pair_q"][c_key] < 0.05))
            rec[f"proc_fdr_{c_key}"] = int(np.sum(mode_results["proc"]["pair_q"][c_key] < 0.05))
            rec[f"clean_fdr_{c_key}"] = int(np.sum(mode_results["clean"]["pair_q"][c_key] < 0.05))
        summary_rows.append(rec)

    return summary_rows, roi_rows_raw, roi_rows_proc, roi_rows_clean


def _analyze_intersubject_structure(
    bundle: dict[str, Any],
    lang: str = "ru",
    hws_metric_id: str = "h_ws_dyadic",
) -> dict[str, Any]:
    """
    Анализ различий между испытуемыми (внутри группы):
      - индивидуальные профили реактивности (альфа, энтропия Россо, сложность);
      - PCA, матрица евклидовых расстояний (на z-признаках) и корреляция топографии;
      - иерархическая кластеризация (Ward, k=2 и k=3);
      - оценка удалённости от центра группы (кандидаты в выбросы / подгруппы).
    """
    subjects = bundle["subjects"]
    conds = bundle["conditions"]
    roi_names = bundle["roi_names"]
    obs_df = bundle["obs_df"]
    n_subj = len(subjects)

    alpha_idx = next(i for i, b in enumerate(BAND_SPECS) if b["id"] == "alpha")
    post_mask = np.array(
        [any(k in r.lower() for k in POSTERIOR_KEYWORDS) for r in roi_names], dtype=bool
    )
    if not np.any(post_mask):
        post_mask = np.ones(len(roi_names), dtype=bool)

    # Усреднённые по условиям индивидуальные профили: shape (N, 68)
    alpha_diff_mean = np.mean(
        bundle["power_ec"][:, :, alpha_idx, :] - bundle["power_eo"][:, :, alpha_idx, :], axis=1
    )
    alpha_eo_mean = np.mean(bundle["power_eo"][:, :, alpha_idx, :], axis=1)
    hws_idx = next((i for i, s in enumerate(NONLINEAR_SPECS) if s["id"] == hws_metric_id), 1)
    hws_eo_mean = np.mean(bundle["nl_eo"][:, :, hws_idx, :], axis=1)
    hpe_eo_mean = np.mean(bundle["nl_eo"][:, :, 2, :], axis=1)
    cmpr_eo_mean = np.mean(bundle["nl_eo"][:, :, 3, :], axis=1)

    # Композитный профиль субъекта (без утечки масштабов — стандартизуем столбцы перед PCA и Ward)
    comp_raw = np.hstack([alpha_diff_mean, hws_eo_mean, hpe_eo_mean])
    comp_z = StandardScaler().fit_transform(comp_raw)

    n_comp = min(4, n_subj - 1, comp_z.shape[1])
    pca = PCA(n_components=n_comp)
    pca_scores = pca.fit_transform(comp_z)

    d_euc_vec = pdist(comp_z, metric="euclidean")
    d_euc_mat = squareform(d_euc_vec)
    link_ward = linkage(d_euc_vec, method="ward")
    cl_k2 = fcluster(link_ward, t=2, criterion="maxclust")
    cl_k3 = fcluster(link_ward, t=min(3, n_subj), criterion="maxclust")

    # Топографическая корреляция (по нестандартизованному профилю альфа-реактивности 68 ROI)
    corr_topo = np.corrcoef(alpha_diff_mean)
    corr_topo = np.nan_to_num(corr_topo, nan=0.0)

    # Расстояние каждого субъекта до среднего профиля группы
    mean_dist = np.array(
        [float(np.mean(np.delete(d_euc_mat[i], i))) for i in range(n_subj)], dtype=np.float64
    )
    dist_z = (mean_dist - np.mean(mean_dist)) / max(float(np.std(mean_dist, ddof=1)), 1e-12)

    # ICC по всем 68 ROI для ключевых признаков
    icc_alpha_react = compute_icc_3_1(
        bundle["power_ec"][:, :, alpha_idx, :] - bundle["power_eo"][:, :, alpha_idx, :]
    )
    icc_alpha_eo = compute_icc_3_1(bundle["power_eo"][:, :, alpha_idx, :])
    icc_hws_eo = compute_icc_3_1(bundle["nl_eo"][:, :, hws_idx, :])
    icc_hpe_eo = compute_icc_3_1(bundle["nl_eo"][:, :, 2, :])

    subject_rows: list[dict[str, Any]] = []
    for i, sid in enumerate(subjects):
        sub_obs = obs_df[obs_df["subject_id"] == sid]
        a_post_diff = float(np.mean(alpha_diff_mean[i, post_mask]))
        a_supp_pct = float((1.0 - 10.0 ** (-a_post_diff / 10.0)) * 100.0)
        hws_ec_i = float(np.mean(bundle["nl_ec"][i, :, hws_idx, post_mask]))
        hws_eo_i = float(np.mean(bundle["nl_eo"][i, :, hws_idx, post_mask]))
        hpe_ec_i = float(np.mean(bundle["nl_ec"][i, :, 2, post_mask]))
        hpe_eo_i = float(np.mean(bundle["nl_eo"][i, :, 2, post_mask]))
        cmpr_ec_i = float(np.mean(bundle["nl_ec"][i, :, 3, post_mask]))
        cmpr_eo_i = float(np.mean(bundle["nl_eo"][i, :, 3, post_mask]))
        mean_corr_i = float(np.mean(np.delete(corr_topo[i], i)))

        subject_rows.append(
            {
                "subject_id": sid,
                "alpha_post_diff_db": round(a_post_diff, 3),
                "alpha_post_supp_pct": round(a_supp_pct, 2),
                "hws_post_ec": round(hws_ec_i, 4),
                "hws_post_eo": round(hws_eo_i, 4),
                "hws_post_diff": round(hws_ec_i - hws_eo_i, 4),
                "hpe_post_ec": round(hpe_ec_i, 4),
                "hpe_post_eo": round(hpe_eo_i, 4),
                "hpe_post_diff": round(hpe_ec_i - hpe_eo_i, 4),
                "cmpr_post_ec": round(cmpr_ec_i, 4),
                "cmpr_post_eo": round(cmpr_eo_i, 4),
                "mean_rms": round(float(sub_obs["rms"].mean()), 4),
                "total_ica_excl": int(sub_obs["ica_excluded"].sum()),
                "pc1": round(float(pca_scores[i, 0]), 4),
                "pc2": round(float(pca_scores[i, 1]), 4) if n_comp >= 2 else 0.0,
                "cluster_k2": int(cl_k2[i]),
                "cluster_k3": int(cl_k3[i]),
                "mean_topo_corr": round(mean_corr_i, 3),
                "mean_dist": round(float(mean_dist[i]), 3),
                "dist_z": round(float(dist_z[i]), 3),
            }
        )

    icc_rows = []
    for r_idx, raw_name in enumerate(roi_names):
        icc_rows.append(
            {
                "roi_idx": r_idx,
                "raw_name": raw_name,
                "loc_name": translate_roi_name(raw_name, lang=lang),
                "icc_alpha_react": float(icc_alpha_react[r_idx]),
                "icc_alpha_eo": float(icc_alpha_eo[r_idx]),
                "icc_hws_eo": float(icc_hws_eo[r_idx]),
                "icc_hpe_eo": float(icc_hpe_eo[r_idx]),
            }
        )

    return {
        "subject_rows": subject_rows,
        "icc_rows": icc_rows,
        "pca_explained_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "pca_scores": pca_scores,
        "dist_euclidean": d_euc_mat,
        "corr_topography": corr_topo,
        "linkage_ward": link_ward,
        "cluster_k2": cl_k2,
        "cluster_k3": cl_k3,
        "conditions": conds,
    }


def run_phase2_pipeline(
    manifest_path: str | Path,
    conditions: tuple[str, ...] = ("fon", "other", "own"),
    deconfound_method: str = "within_1stage",
    ridge_alpha: float = 1.0,
    covariates_csv: str | Path | None = None,
    win_sec_psd: float = 2.0,
    win_sec_nl: float = 4.0,
    overlap: float = 0.5,
    max_block_sec: float | None = None,
    lang: str = "ru",
    morlet_scale_norm: str = "octave",
    hws_cluster_metric: str = "h_ws_dyadic",
) -> dict[str, Any]:
    bundle = load_multicondition_features(
        manifest_path=manifest_path,
        conditions=conditions,
        win_sec_psd=win_sec_psd,
        win_sec_nl=win_sec_nl,
        overlap=overlap,
        max_block_sec=max_block_sec,
        morlet_scale_norm=morlet_scale_norm,
    )

    ext_cov = None
    if covariates_csv is not None:
        ext_cov = load_external_covariates_csv(covariates_csv, bundle["subjects"])

    cov_balance = audit_covariate_balance(
        bundle["obs_df"],
        cov_cols=[
            "log_rms", "ica_excluded", "ica_blink_excluded",
            "ica_muscle_excluded", "duration_sec", "ec_sec", "eo_sec",
            "rms_before", "rms_after",
        ],
        reference="fon" if "fon" in bundle["conditions"] else bundle["conditions"][0],
    )
    nl_ec_eo = _evaluate_nonlinear_ec_eo(bundle, lang=lang)
    lmm_summary, lmm_raw, lmm_proc, lmm_clean = _run_lmm_suite(
        bundle,
        deconfound_method=deconfound_method,
        ridge_alpha=ridge_alpha,
        external_cov_df=ext_cov,
        lang=lang,
    )
    intersubj = _analyze_intersubject_structure(
        bundle, lang=lang, hws_metric_id=hws_cluster_metric
    )

    return {
        "bundle": bundle,
        "covariate_balance": cov_balance,
        "nl_ec_eo": nl_ec_eo,
        "lmm_summary": lmm_summary,
        "lmm_roi_raw": lmm_raw,
        "lmm_roi_proc": lmm_proc,
        "lmm_roi_clean": lmm_clean,
        "intersubj": intersubj,
        "params": {
            "conditions": list(bundle["conditions"]),
            "deconfound_method": deconfound_method,
            "ridge_alpha": float(ridge_alpha),
            "covariates_csv": str(covariates_csv) if covariates_csv else None,
            "win_sec_psd": float(win_sec_psd),
            "win_sec_nl": float(win_sec_nl),
            "overlap": float(overlap),
            "max_block_sec": max_block_sec,
            "morlet_scale_norm": morlet_scale_norm,
            "hws_cluster_metric": hws_cluster_metric,
            "lmm_cov_mode": "none" if deconfound_method.lower() == "none" else "within_1stage",
        },
    }