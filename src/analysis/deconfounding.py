from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

PROCEDURAL_COVARIATES: tuple[str, ...] = ("ica_excluded", "duration_sec")
SIGNAL_QC_COVARIATES: tuple[str, ...] = ("log_rms",)
DEFAULT_TECH_COVARIATES: tuple[str, ...] = SIGNAL_QC_COVARIATES + PROCEDURAL_COVARIATES


def build_technical_covariates(subjects_info: list[dict[str, Any]]) -> pd.DataFrame:
    """Формирует таблицу технических ковариат из метаданных записей и QC."""
    rows: list[dict[str, Any]] = []
    for info in subjects_info:
        qc = info.get("qc", {})
        rms = float(qc.get("rms", 0.0))
        prep = info.get("preprocess", {}) or {}
        excl_list = prep.get("excluded_components", []) or []
        n_blink = sum(1 for c in excl_list if isinstance(c, dict) and c.get("type") == "eye blink")
        n_muscle = sum(1 for c in excl_list if isinstance(c, dict) and c.get("type") == "muscle artifact")
        n_heart = sum(1 for c in excl_list if isinstance(c, dict) and c.get("type") == "heart beat")
        rows.append(
            {
                "subject_id": str(info["subject_id"]),
                "rms": rms,
                "log_rms": float(math.log(max(rms, 1e-12))),
                "ica_excluded": float(info.get("ica_excluded", len(excl_list))),
                "ica_blink_excluded": float(n_blink),
                "ica_muscle_excluded": float(n_muscle),
                "ica_heart_excluded": float(n_heart),
                "duration_sec": float(info.get("duration_sec", 0.0)),
                "ec_sec": float(info.get("ec_sec", 0.0)),
                "eo_sec": float(info.get("eo_sec", 0.0)),
                "n_win_ec": float(info.get("n_win_ec", 0)),
                "n_win_eo": float(info.get("n_win_eo", 0)),
                "frac_negative": float(qc.get("frac_negative", 0.5)),
                "rms_before": float(prep.get("rms_before", np.nan)),
                "rms_after": float(prep.get("rms_after", np.nan)),
            }
        )
    return pd.DataFrame(rows)


def load_external_covariates_csv(
    csv_path: str | Path,
    subject_ids: list[str],
    id_col: str = "subject_id",
) -> pd.DataFrame:
    """
    Загружает внешнюю таблицу метаданных (например, пол, возраст, клиника) и
    выравнивает строки по списку subject_ids с one-hot кодированием категорий.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл ковариат не найден: {path}")

    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise ValueError(f"В CSV отсутствует обязательная колонка '{id_col}'.")

    df = df.copy()
    df[id_col] = df[id_col].astype(str)
    df = df.drop_duplicates(subset=[id_col], keep="first").set_index(id_col)
    df_aligned = df.reindex([str(s) for s in subject_ids])
    df_num = pd.get_dummies(df_aligned, drop_first=True, dtype=float)
    df_num.index = pd.RangeIndex(len(subject_ids))
    return df_num


def residualize_covariates(
    X: np.ndarray,
    cov_df: pd.DataFrame,
    method: str = "ridge",
    ridge_alpha: float = 1.0,
    preserve_mean: bool = True,
    fit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Удаляет линейный вклад ковариат из матрицы признаков X (N, F).
    При указании fit_mask регрессия, импутация и масштабирование обучаются ТОЛЬКО
    на выборке fit_mask == True (защита от утечки в LOSO).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Ожидалась 2D-матрица признаков (N, F), получено {X_arr.shape}.")
    if len(cov_df) != X_arr.shape[0]:
        raise ValueError(f"Строк ковариат ({len(cov_df)}) != строк признаков ({X_arr.shape[0]}).")

    if cov_df.shape[1] == 0 or method.lower() == "none":
        return X_arr.copy(), {
            "method": "none",
            "covariates": [],
            "n_fit": int(X_arr.shape[0]),
            "mean_r2": 0.0,
            "max_r2": 0.0,
            "r2_per_feature": np.zeros(X_arr.shape[1], dtype=np.float64),
        }

    mask = (
        np.ones(X_arr.shape[0], dtype=bool)
        if fit_mask is None
        else np.asarray(fit_mask, dtype=bool)
    )
    if int(mask.sum()) < 3:
        return X_arr.copy(), {
            "method": method.lower(),
            "covariates": list(cov_df.columns),
            "n_fit": int(mask.sum()),
            "mean_r2": 0.0,
            "max_r2": 0.0,
            "r2_per_feature": np.zeros(X_arr.shape[1], dtype=np.float64),
        }

    C = cov_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    for j in range(C.shape[1]):
        col_train = C[mask, j]
        finite_train = col_train[np.isfinite(col_train)]
        med = float(np.median(finite_train)) if finite_train.size > 0 else 0.0
        bad = ~np.isfinite(C[:, j])
        if np.any(bad):
            C[bad, j] = med

    stds = np.std(C[mask], axis=0)
    keep = stds > 1e-12
    if not np.any(keep):
        return X_arr.copy(), {
            "method": method.lower(),
            "covariates": [],
            "n_fit": int(mask.sum()),
            "mean_r2": 0.0,
            "max_r2": 0.0,
            "r2_per_feature": np.zeros(X_arr.shape[1], dtype=np.float64),
        }

    C = C[:, keep]
    kept_names = [str(col) for col, k in zip(cov_df.columns, keep) if k]

    scaler = StandardScaler()
    C_train = scaler.fit_transform(C[mask])
    C_all = scaler.transform(C)

    X_train = X_arr[mask]
    m_low = method.lower()
    if m_low == "ridge":
        reg: Any = Ridge(alpha=float(ridge_alpha), fit_intercept=True)
    elif m_low == "ols":
        reg = LinearRegression(fit_intercept=True)
    else:
        raise ValueError(f"Неизвестный метод очистки '{method}'. Используйте: none | ols | ridge.")

    reg.fit(C_train, X_train)
    pred_train = reg.predict(C_train)
    pred_all = reg.predict(C_all)

    ss_res = np.sum((X_train - pred_train) ** 2, axis=0)
    ss_tot = np.sum((X_train - np.mean(X_train, axis=0, keepdims=True)) ** 2, axis=0)
    r2 = np.divide(
        1.0 - ss_res / np.maximum(ss_tot, 1e-24),
        1.0,
        out=np.zeros(X_arr.shape[1], dtype=np.float64),
        where=ss_tot > 1e-24,
    )
    r2 = np.clip(r2, 0.0, 1.0)

    X_clean = X_arr - pred_all
    if preserve_mean:
        X_clean = X_clean + np.mean(X_train, axis=0, keepdims=True)

    return X_clean, {
        "method": m_low,
        "ridge_alpha": float(ridge_alpha) if m_low == "ridge" else None,
        "covariates": kept_names,
        "n_fit": int(mask.sum()),
        "mean_r2": float(np.mean(r2)),
        "max_r2": float(np.max(r2)),
        "r2_per_feature": r2,
    }


def fit_lmm_random_intercept(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    df_override: int | None = None,
) -> dict[str, Any]:
    """
    Точная REML-оценка линейной смешанной модели со случайным свободным членом:
        y = X * beta + u_group + eps,   u_group ~ N(0, tau^2),  eps ~ N(0, sigma^2).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    n, p = X_arr.shape
    uniq, inv = np.unique(groups, return_inverse=True)
    g_count = len(uniq)
    group_idx = [np.where(inv == g)[0] for g in range(g_count)]

    def _profile(gamma: float) -> tuple[float, np.ndarray, float, np.ndarray]:
        gamma = max(0.0, float(gamma))
        XtVinvX = np.zeros((p, p), dtype=np.float64)
        XtVinvy = np.zeros(p, dtype=np.float64)
        logdetV = 0.0
        for idx in group_idx:
            m = len(idx)
            c = gamma / (1.0 + m * gamma)
            Xg = X_arr[idx]
            yg = y_arr[idx]
            sumX = Xg.sum(axis=0)
            sumy = float(yg.sum())
            XtVinvX += Xg.T @ Xg - c * np.outer(sumX, sumX)
            XtVinvy += Xg.T @ yg - c * sumX * sumy
            logdetV += math.log1p(m * gamma)

        reg_mat = XtVinvX + 1e-12 * np.eye(p)
        beta = np.linalg.solve(reg_mat, XtVinvy)
        r_sum = 0.0
        for idx in group_idx:
            m = len(idx)
            c = gamma / (1.0 + m * gamma)
            rg = y_arr[idx] - X_arr[idx] @ beta
            sr = float(rg.sum())
            r_sum += float(np.dot(rg, rg)) - c * sr * sr

        df_reml = max(1, n - p)
        sigma2 = max(r_sum / df_reml, 1e-24)
        sign, logdet_x = np.linalg.slogdet(reg_mat)
        if sign <= 0:
            logdet_x = 0.0
        neg2_reml = logdetV + float(logdet_x) + df_reml * math.log(sigma2)
        return neg2_reml, beta, sigma2, XtVinvX

    res0 = _profile(0.0)
    opt = minimize_scalar(
        lambda lg: _profile(math.exp(lg))[0],
        bounds=(-12.0, 10.0),
        method="bounded",
    )
    best_gamma = math.exp(float(opt.x))
    res_best = _profile(best_gamma)
    if res0[0] <= res_best[0]:
        best_gamma = 0.0
        neg2_reml, beta, sigma2, XtVinvX = res0
    else:
        neg2_reml, beta, sigma2, XtVinvX = res_best

    tau2 = best_gamma * sigma2
    denom = tau2 + sigma2
    icc = float(tau2 / denom) if denom > 0.0 else 0.0

    cov_beta = sigma2 * np.linalg.pinv(XtVinvX)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 0.0))
    t_vals = np.divide(beta, se, out=np.zeros_like(beta), where=se > 1e-15)
    df_approx = int(df_override) if df_override is not None else max(1, n - g_count - (p - 1))
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_approx)

    return {
        "beta": beta,
        "se": se,
        "t": t_vals,
        "p": p_vals,
        "cov_beta": cov_beta,
        "sigma2": float(sigma2),
        "tau2": float(tau2),
        "icc": icc,
        "df": df_approx,
        "n_obs": int(n),
        "n_groups": int(g_count),
        "neg2_reml": float(neg2_reml),
    }


def fit_condition_mixed_effects(
    df_long: pd.DataFrame,
    value_col: str,
    condition_col: str = "condition",
    subject_col: str = "subject_id",
    covariate_cols: list[str] | None = None,
    reference: str = "fon",
) -> dict[str, Any]:
    """
    Подгоняет смешанную модель:
        value ~ C(condition, reference) + centered_covariates + (1 | subject_id)
    Возвращает общий F-тест по условию, все попарные контрасты, ICC и коэффициенты ковариат.
    """
    df = df_long.copy()
    valid = np.isfinite(pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64))
    df = df.loc[valid].reset_index(drop=True)

    y = df[value_col].to_numpy(dtype=np.float64)
    groups = df[subject_col].astype(str).to_numpy()
    cond_raw = df[condition_col].astype(str).to_numpy()
    uniq_conds = sorted(set(cond_raw.tolist()))
    if len(uniq_conds) < 2:
        raise ValueError("Для сравнения условий требуется минимум 2 уникальных условия.")

    if reference in uniq_conds:
        ordered_conds = [reference] + [c for c in uniq_conds if c != reference]
    else:
        ordered_conds = uniq_conds
    ref = ordered_conds[0]

    cols_X: list[np.ndarray] = [np.ones(len(df), dtype=np.float64)]
    names_X: list[str] = ["intercept"]
    n_cond_dummies = len(ordered_conds) - 1

    for cond in ordered_conds[1:]:
        cols_X.append((cond_raw == cond).astype(np.float64))
        names_X.append(f"cond[{cond}-{ref}]")

    used_covs: list[str] = []
    if covariate_cols:
        for col in covariate_cols:
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                continue
            med = float(np.median(finite))
            vals[~np.isfinite(vals)] = med
            if np.std(vals) <= 1e-12:
                continue
            cols_X.append(vals - float(np.mean(vals)))
            names_X.append(col)
            used_covs.append(col)

    X = np.column_stack(cols_X)
    n_subj = len(set(groups.tolist()))
    df_cond = max(1, len(df) - n_subj - n_cond_dummies - len(used_covs))
    fit = fit_lmm_random_intercept(y, X, groups, df_override=df_cond)

    beta = fit["beta"]
    cov_beta = fit["cov_beta"]

    # Общий Wald F-тест на равенство всех условий
    C = np.zeros((n_cond_dummies, X.shape[1]), dtype=np.float64)
    for i in range(n_cond_dummies):
        C[i, 1 + i] = 1.0
    Cb = C @ beta
    mid = C @ cov_beta @ C.T
    f_stat = float((Cb.T @ np.linalg.pinv(mid) @ Cb) / float(n_cond_dummies))
    f_stat = max(0.0, f_stat)
    p_omnibus = float(stats.f.sf(f_stat, n_cond_dummies, df_cond))

    # Все попарные контрасты между условиями (включая own - other)
    contrasts: dict[str, dict[str, float]] = {}
    for i in range(len(ordered_conds)):
        for j in range(i + 1, len(ordered_conds)):
            c_low, c_high = ordered_conds[i], ordered_conds[j]
            vec = np.zeros(X.shape[1], dtype=np.float64)
            if j > 0:
                vec[j] += 1.0
            if i > 0:
                vec[i] -= 1.0
            est = float(np.dot(vec, beta))
            se = float(math.sqrt(max(float(vec.T @ cov_beta @ vec), 0.0)))
            t_val = est / se if se > 1e-15 else 0.0
            p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_cond))
            contrasts[f"{c_high}-{c_low}"] = {
                "estimate": est,
                "se": se,
                "t": float(t_val),
                "p": p_val,
            }

    cov_effects: dict[str, dict[str, float]] = {}
    for k_idx, col in enumerate(used_covs):
        idx = 1 + n_cond_dummies + k_idx
        cov_effects[col] = {
            "estimate": float(beta[idx]),
            "se": float(fit["se"][idx]),
            "t": float(fit["t"][idx]),
            "p": float(fit["p"][idx]),
        }

    return {
        "conditions": ordered_conds,
        "reference": ref,
        "used_covariates": used_covs,
        "f_stat": f_stat,
        "df1": int(n_cond_dummies),
        "df2": int(df_cond),
        "p_omnibus": p_omnibus,
        "icc": fit["icc"],
        "tau2": fit["tau2"],
        "sigma2": fit["sigma2"],
        "contrasts": contrasts,
        "covariate_effects": cov_effects,
        "n_obs": fit["n_obs"],
        "n_subjects": fit["n_groups"],
    }


def compute_icc_3_1(cube: np.ndarray) -> np.ndarray:
    """
    Внутриклассовая корреляция ICC(3, 1) (двухфакторная смешанная модель, согласованность)
    для тензора формы (n_subjects, n_conditions, n_features).
    Высокий ICC означает, что признак является устойчивым индивидуальным «отпечатком» человека.
    """
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Ожидался 3D-тензор (N, C, F), получено {arr.shape}.")
    n, k, f = arr.shape
    if n < 2 or k < 2:
        return np.zeros(f, dtype=np.float64)

    mean_s = np.mean(arr, axis=1, keepdims=True)
    mean_c = np.mean(arr, axis=0, keepdims=True)
    grand = np.mean(arr, axis=(0, 1), keepdims=True)

    ss_s = k * np.sum((mean_s - grand) ** 2, axis=0)[0]
    ss_c = n * np.sum((mean_c - grand) ** 2, axis=1)[0]
    ss_tot = np.sum((arr - grand) ** 2, axis=(0, 1))
    ss_e = np.maximum(ss_tot - ss_s - ss_c, 0.0)

    ms_s = ss_s / float(n - 1)
    ms_e = ss_e / float((n - 1) * (k - 1))
    denom = ms_s + float(k - 1) * ms_e
    icc = np.divide(ms_s - ms_e, denom, out=np.zeros(f, dtype=np.float64), where=denom > 1e-24)
    return np.clip(icc, -1.0, 1.0)

def add_within_subject_covariates(
    df: pd.DataFrame,
    cov_cols: list[str] | tuple[str, ...],
    subject_col: str = "subject_id",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Добавляет внутрисубъектные отклонения x_within = x_ij - mean_i(x).
    В сбалансированной повторной панели (1 | subject_id) уже поглощает межсубъектное
    среднее, поэтому внутрисубъектные ковариаты полностью убирают парадокс Симпсона
    без лишней траты степеней свободы.
    """
    out = df.copy()
    within_cols: list[str] = []
    for col in cov_cols:
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            continue
        global_med = float(np.median(finite))
        out[col] = np.where(np.isfinite(vals), vals, np.nan)
        out[col] = out[col].fillna(out.groupby(subject_col)[col].transform("mean")).fillna(global_med)
        subj_mean = out.groupby(subject_col)[col].transform("mean")
        w_col = f"{col}_within"
        out[w_col] = out[col] - subj_mean
        within_cols.append(w_col)
    return out, within_cols


def audit_covariate_balance(
    obs_df: pd.DataFrame,
    cov_cols: list[str] | tuple[str, ...],
    condition_col: str = "condition",
    subject_col: str = "subject_id",
    reference: str = "fon",
) -> list[dict[str, Any]]:
    """
    Проверяет до анализа мозга, не зависят ли сами ковариаты от экспериментального условия
    (cov ~ condition + (1 | subject_id)) и какая доля их дисперсии межсубъектная.
    """
    rows: list[dict[str, Any]] = []
    for col in cov_cols:
        if col not in obs_df.columns:
            continue
        vals = pd.to_numeric(obs_df[col], errors="coerce")
        if vals.notna().sum() < 6 or float(vals.std()) <= 1e-12:
            continue
        df_tmp = obs_df[[subject_col, condition_col]].copy()
        df_tmp["val"] = vals
        tot_var = float(vals.var(ddof=1))
        wth_ss = float(
            df_tmp.dropna(subset=["val"])
            .groupby(subject_col)["val"]
            .apply(lambda s: float(((s - s.mean()) ** 2).sum()))
            .sum()
        )
        n_valid = int(vals.notna().sum())
        btw_share = max(0.0, min(1.0, 1.0 - (wth_ss / max((n_valid - 1) * tot_var, 1e-24))))

        fit = fit_condition_mixed_effects(
            df_tmp,
            value_col="val",
            condition_col=condition_col,
            subject_col=subject_col,
            reference=reference,
        )
        rec: dict[str, Any] = {
            "covariate": col,
            "btw_share_pct": round(btw_share * 100.0, 1),
            "wth_share_pct": round((1.0 - btw_share) * 100.0, 1),
            "f_stat": round(float(fit["f_stat"]), 3),
            "p_omnibus": float(fit["p_omnibus"]),
            "cond_means": ", ".join(
                f"{c}={float(df_tmp.loc[df_tmp[condition_col]==c, 'val'].mean()):.4g}"
                for c in fit["conditions"]
            ),
            "imbalanced": bool(
                fit["p_omnibus"] < 0.05
                or any(v["p"] < 0.05 for v in fit["contrasts"].values())
            ),
        }
        for c_key, c_val in fit["contrasts"].items():
            rec[f"p_{c_key}"] = float(c_val["p"])
        rows.append(rec)
    return rows