from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.connectivity.dynamic_graphs import STATE_EC, STATE_EO, extract_dynamic_dataset

CORE5_BANDS: tuple[str, ...] = ("theta", "alpha", "beta1", "beta2", "beta4")


def _select_state(arr_s_c_2_f: np.ndarray, state: str) -> np.ndarray:
    if state == "EC":
        return arr_s_c_2_f[:, :, STATE_EC, :].astype(np.float64, copy=False)
    if state == "EO":
        return arr_s_c_2_f[:, :, STATE_EO, :].astype(np.float64, copy=False)
    if state == "EC-EO":
        return (arr_s_c_2_f[:, :, STATE_EC, :] - arr_s_c_2_f[:, :, STATE_EO, :]).astype(np.float64)
    if state == "EC+EO":
        return np.concatenate(
            [arr_s_c_2_f[:, :, STATE_EC, :], arr_s_c_2_f[:, :, STATE_EO, :]], axis=2
        ).astype(np.float64)
    raise ValueError(f"Неизвестный state: {state}")


def _build_cov_array(qc_df: pd.DataFrame, subjects: list[str], conditions: list[str], state: str) -> np.ndarray:
    if state == "EC":
        cols = ["log_rms", "ica_excluded", "n_win_ec"]
    elif state == "EO":
        cols = ["log_rms", "ica_excluded", "n_win_eo"]
    else:
        cols = ["log_rms", "ica_excluded", "n_win_ec", "n_win_eo"]
    lut = qc_df.set_index(["subject_id", "condition"])
    out = np.empty((len(subjects), len(conditions), len(cols)), dtype=np.float64)
    for s_i, sid in enumerate(subjects):
        for c_i, cond in enumerate(conditions):
            row = lut.loc[(sid, cond)]
            out[s_i, c_i] = [float(row[col]) for col in cols]
    return out


def _eval_loso_ridge_perm(
    blocks: list[np.ndarray],
    cond_indices: list[int],
    norm_mode: str,
    n_perm: int,
    ridge_scale: float,
    seed: int,
) -> dict[str, Any]:
    # blocks: список массивов (n_subj, n_cond_all, feat_b); при >1 блоке даём равную L2-энергию
    n_subj = int(blocks[0].shape[0])
    k_cls = len(cond_indices)

    proc_blocks: list[np.ndarray] = []
    for blk in blocks:
        b = blk.astype(np.float64, copy=True)
        if norm_mode == "subj_center":
            b -= np.mean(b, axis=1, keepdims=True)
        proc_blocks.append(b[:, cond_indices, :].reshape(n_subj * k_cls, -1))

    subj_ids = np.repeat(np.arange(n_subj), k_cls)
    y_obs = np.tile(np.arange(k_cls), n_subj)

    rng = np.random.default_rng(seed)
    y_perms = np.empty((n_subj * k_cls, n_perm), dtype=np.int64)
    for p in range(n_perm):
        for s in range(n_subj):
            y_perms[s * k_cls : (s + 1) * k_cls, p] = rng.permutation(k_cls)

    # Матрица one-hot целей: [наблюдаемые | n_perm перестановок]
    n_obs = n_subj * k_cls
    b_all = np.zeros((n_obs, (n_perm + 1) * k_cls), dtype=np.float64)
    b_all[np.arange(n_obs), y_obs] = 1.0
    for p in range(n_perm):
        col_off = (p + 1) * k_cls
        b_all[np.arange(n_obs), col_off + y_perms[:, p]] = 1.0

    preds_all = np.empty((n_obs, n_perm + 1), dtype=np.int64)
    total_dims = sum(b.shape[1] for b in proc_blocks)

    for s_te in range(n_subj):
        tr = subj_ids != s_te
        te = ~tr
        n_tr = int(np.sum(tr))

        k_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
        k_te = np.zeros((int(np.sum(te)), n_tr), dtype=np.float64)
        p_eff_total = 0.0

        for b in proc_blocks:
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(b[tr])
            x_te = scaler.transform(b[te])
            active = int(np.sum(scaler.scale_ > 1e-12))
            if active == 0:
                continue
            w = 1.0 / float(active) if len(proc_blocks) > 1 else 1.0
            k_tr += w * (x_tr @ x_tr.T)
            k_te += w * (x_te @ x_tr.T)
            p_eff_total += (1.0 if len(proc_blocks) > 1 else float(active))

        alpha = max(1e-3, float(ridge_scale) * max(p_eff_total, 1.0))
        y_tr = b_all[tr]
        y_mean = np.mean(y_tr, axis=0, keepdims=True)
        coef = np.linalg.solve(k_tr + alpha * np.eye(n_tr, dtype=np.float64), y_tr - y_mean)
        scores = (k_te @ coef + y_mean).reshape(int(np.sum(te)), n_perm + 1, k_cls)
        preds_all[te] = np.argmax(scores, axis=2)

    obs_acc = float(np.mean(preds_all[:, 0] == y_obs))
    if n_perm > 0:
        perm_accs = np.mean(preds_all[:, 1:] == y_perms, axis=0)
        perm_p = float((np.sum(perm_accs >= obs_acc - 1e-12) + 1) / (n_perm + 1))
        perm_mean = float(np.mean(perm_accs))
    else:
        perm_p = float("nan")
        perm_mean = float("nan")

    # Усреднённая по людям (subject-level) матрица ошибок
    cm = np.zeros((k_cls, k_cls), dtype=int)
    for yt, yp in zip(y_obs, preds_all[:, 0]):
        cm[yt, yp] += 1

    return {
        "n_dims": int(total_dims),
        "bal_acc": obs_acc,
        "chance": 1.0 / float(k_cls),
        "perm_mean": perm_mean,
        "perm_p": perm_p,
        "n_correct": int(np.sum(preds_all[:, 0] == y_obs)),
        "n_total": int(n_obs),
        "cm": cm.tolist(),
    }


def _eval_snapshot_baseline(
    x_snap: np.ndarray,
    rec_mean_s_c_f: np.ndarray,
    snap_subj: np.ndarray,
    snap_cond: np.ndarray,
    cond_indices: list[int],
    n_subj: int,
    norm_mode: str,
    c_val: float = 0.05,
) -> dict[str, Any]:
    keep = np.isin(snap_cond, cond_indices)
    x = x_snap[keep].astype(np.float64, copy=True)
    s_arr = snap_subj[keep]
    c_raw = snap_cond[keep]
    cond_map = {orig: new for new, orig in enumerate(cond_indices)}
    y_arr = np.asarray([cond_map[int(c)] for c in c_raw], dtype=np.int64)
    k_cls = len(cond_indices)

    if norm_mode == "subj_center":
        # Равновзвешенное безметочное среднее по 3 записям испытуемого
        subj_base = np.mean(rec_mean_s_c_f, axis=1)  # (n_subj, F)
        x -= subj_base[s_arr]

    snap_preds = np.empty_like(y_arr)
    rec_true: list[int] = []
    rec_pred: list[int] = []

    for s_te in range(n_subj):
        tr = s_arr != s_te
        te = ~tr
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[tr])
        x_te = scaler.transform(x[te])

        # Равный вес каждому (subject, condition) в train, чтобы длина записи не влияла
        pairs = s_arr[tr] * k_cls + y_arr[tr]
        uniq, cnts = np.unique(pairs, return_counts=True)
        cnt_lut = dict(zip(uniq.tolist(), cnts.tolist()))
        sw_tr = np.asarray([1.0 / cnt_lut[int(p)] for p in pairs], dtype=np.float64)
        sw_tr *= len(sw_tr) / np.sum(sw_tr)

        clf = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs")
        clf.fit(x_tr, y_arr[tr], sample_weight=sw_tr)
        proba = clf.predict_proba(x_te)
        snap_preds[te] = clf.classes_[np.argmax(proba, axis=1)]

        y_te = y_arr[te]
        for c_k in range(k_cls):
            m = y_te == c_k
            if np.any(m):
                rec_true.append(c_k)
                rec_pred.append(int(clf.classes_[np.argmax(np.mean(proba[m], axis=0))]))

    return {
        "n_snaps": int(len(y_arr)),
        "snap_bal_acc": float(balanced_accuracy_score(y_arr, snap_preds)),
        "rec_bal_acc": float(balanced_accuracy_score(rec_true, rec_pred)),
        "chance": 1.0 / float(k_cls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Этап 3b (шаг 1): извлечение A(t) + LOSO бейзлайны.")
    parser.add_argument("--manifest", default="data/processed/manifest.json")
    parser.add_argument("--out-dir", default="results/phase3b")
    parser.add_argument("--conditions", nargs="+", default=["fon", "other", "own"])
    parser.add_argument("--win-sec", type=float, default=8.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--half-bw", type=float, default=1.0)
    parser.add_argument("--freq-stride-hz", type=float, default=0.5)
    parser.add_argument("--boundary-pad-sec", type=float, default=0.5)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-perm", type=int, default=500)
    parser.add_argument("--ridge-scale", type=float, default=1.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-snap-baseline", action="store_true")
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "dynamic_dwpli.npz"

    if args.force or not npz_path.exists():
        t0 = time.perf_counter()
        extract_dynamic_dataset(
            manifest_path=(ROOT / args.manifest).resolve(),
            out_dir=out_dir,
            conditions=tuple(args.conditions),
            win_sec=args.win_sec,
            overlap=args.overlap,
            half_bw=args.half_bw,
            freq_stride_hz=args.freq_stride_hz,
            boundary_pad_sec=args.boundary_pad_sec,
            out_dtype=args.dtype,
            workers=args.workers,
        )
        print(f"Извлечение завершено за {time.perf_counter() - t0:.1f}с\n")
    else:
        print(f"Используем готовый файл: {npz_path} (для пересчёта добавь --force)\n")

    npz = np.load(npz_path, allow_pickle=False)
    qc_df = pd.read_csv(out_dir / "recording_qc.csv")
    subjects = [str(s) for s in npz["subjects"]]
    conditions = [str(c) for c in npz["conditions"]]
    band_ids = [str(b) for b in npz["band_ids"]]
    n_subj = len(subjects)
    core_idx = [band_ids.index(b) for b in CORE5_BANDS if b in band_ids]
    params = json.loads(str(npz["params_json"]))
    print(f"Параметры датасета: {params}")

    rec_dwpli = npz["rec_dwpli_mean"]       # (N, C, 2, B, E)
    rec_psd = npz["rec_psd_mean"]           # (N, C, 2, B, R)
    rec_str = npz["rec_strength_mean"]      # (N, C, 2, B, R)

    def _flat(arr: np.ndarray, b_idx: list[int] | None) -> np.ndarray:
        sub = arr[:, :, :, b_idx, :] if b_idx is not None else arr
        return sub.reshape(sub.shape[0], sub.shape[1], sub.shape[2], -1)

    psd_all7 = _flat(rec_psd, None)
    psd_core5 = _flat(rec_psd, core_idx)
    str_all7 = _flat(rec_str, None)
    str_core5 = _flat(rec_str, core_idx)
    edg_all7 = _flat(rec_dwpli, None)
    edg_core5 = _flat(rec_dwpli, core_idx)

    tasks: list[tuple[str, list[int]]] = [("3class", [0, 1, 2])]
    for a, b in [("own", "other"), ("own", "fon"), ("other", "fon")]:
        if a in conditions and b in conditions:
            tasks.append((f"{a}_vs_{b}", [conditions.index(a), conditions.index(b)]))

    t1 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for state in ("EC", "EO", "EC-EO", "EC+EO"):
        cov_arr = _build_cov_array(qc_df, subjects, conditions, state)
        feat_specs: list[tuple[str, list[np.ndarray]]] = [
            ("cov_only", [cov_arr]),
            ("psd_core5", [_select_state(psd_core5, state)]),
            ("psd_all7", [_select_state(psd_all7, state)]),
            ("dwpli_str_core5", [_select_state(str_core5, state)]),
            ("dwpli_str_all7", [_select_state(str_all7, state)]),
            ("dwpli_edges_core5", [_select_state(edg_core5, state)]),
            ("dwpli_edges_all7", [_select_state(edg_all7, state)]),
            ("hybrid_compact", [_select_state(psd_core5, state), _select_state(str_core5, state)]),
            ("hybrid_edges", [_select_state(psd_core5, state), _select_state(edg_core5, state)]),
        ]
        for task_name, c_idxs in tasks:
            for feat_name, blks in feat_specs:
                for norm_mode in ("train_z", "subj_center"):
                    seed = (hash((state, task_name, feat_name, norm_mode)) & 0xFFFFFFFF) % 10_000_000
                    res = _eval_loso_ridge_perm(
                        blocks=blks,
                        cond_indices=c_idxs,
                        norm_mode=norm_mode,
                        n_perm=args.n_perm,
                        ridge_scale=args.ridge_scale,
                        seed=seed,
                    )
                    rows.append(
                        {
                            "state": state,
                            "task": task_name,
                            "feature": feat_name,
                            "norm": norm_mode,
                            "n_dims": res["n_dims"],
                            "bal_acc": res["bal_acc"],
                            "chance": res["chance"],
                            "perm_mean": res["perm_mean"],
                            "perm_p": res["perm_p"],
                            "n_correct": res["n_correct"],
                            "n_total": res["n_total"],
                        }
                    )

    df_rec = pd.DataFrame(rows)
    df_rec.to_csv(out_dir / "baselines_recording_loso.csv", index=False)
    print(f"LOSO recording-level бейзлайны ({len(df_rec)} моделей, {args.n_perm} перм.) готовы за {time.perf_counter() - t1:.1f}с\n")

    print("=== 1. Контроль технических ковариат (cov_only) ===")
    cov_sub = df_rec[(df_rec["feature"] == "cov_only") & (df_rec["norm"] == "subj_center")]
    print(cov_sub[["state", "task", "bal_acc", "chance", "perm_p", "n_correct", "n_total"]].to_string(index=False))

    print("\n=== 2. Топ-5 моделей по каждой задаче (recording-level LOSO, сортировка по bal_acc) ===")
    for task_name, _ in tasks:
        sub = (
            df_rec[(df_rec["task"] == task_name) & (df_rec["feature"] != "cov_only")]
            .sort_values(["bal_acc", "perm_p"], ascending=[False, True])
            .head(5)
        )
        print(f"\n-- {task_name} (шанс {sub['chance'].iloc[0]*100:.1f}%) --")
        print(
            sub[["state", "feature", "norm", "n_dims", "bal_acc", "perm_p", "n_correct", "n_total"]].to_string(
                index=False
            )
        )

    print("\n=== 3. Все модели с perm_p < 0.05 (исключая cov_only) ===")
    sig = df_rec[(df_rec["feature"] != "cov_only") & (df_rec["perm_p"] < 0.05)].sort_values(
        ["task", "perm_p", "bal_acc"], ascending=[True, True, False]
    )
    if sig.empty:
        print("Нет моделей с perm_p < 0.05.")
    else:
        print(sig[["task", "state", "feature", "norm", "bal_acc", "chance", "perm_p", "n_correct", "n_total"]].to_string(index=False))

    if not args.skip_snap_baseline:
        t2 = time.perf_counter()
        snap_psd = npz["log_psd"]
        snap_dw = npz["dwpli"]
        snap_state = npz["snap_state"]
        snap_subj = npz["snap_subj_idx"]
        snap_cond = npz["snap_cond_idx"]
        triu_i = npz["triu_i"].astype(np.int64)
        triu_j = npz["triu_j"].astype(np.int64)
        n_roi = int(npz["roi_names"].size)

        # Вычисляем силу узлов (core5) на лету без создания гигантских копий
        snap_rows: list[dict[str, Any]] = []
        for state_name, st_code in (("EC", STATE_EC), ("EO", STATE_EO)):
            m = snap_state == st_code
            x_psd = snap_psd[m][:, core_idx, :].reshape(int(np.sum(m)), -1)
            rec_psd_st = _select_state(psd_core5, state_name)

            # dwPLI strength (core5)
            dw_sub = snap_dw[m][:, core_idx, :].astype(np.float32)
            n_m = int(dw_sub.shape[0])
            n_cb = len(core_idx)
            x_str = np.zeros((n_m, n_cb, n_roi), dtype=np.float32)
            chunk = 512
            for i0 in range(0, n_m, chunk):
                i1 = min(n_m, i0 + chunk)
                blk = dw_sub[i0:i1]
                mat = np.zeros((i1 - i0, n_cb, n_roi, n_roi), dtype=np.float32)
                mat[:, :, triu_i, triu_j] = blk
                mat[:, :, triu_j, triu_i] = blk
                x_str[i0:i1] = np.sum(mat, axis=3) / float(max(n_roi - 1, 1))
            x_str = x_str.reshape(n_m, -1)
            rec_str_st = _select_state(str_core5, state_name)

            s_m = snap_subj[m]
            c_m = snap_cond[m]
            for task_name, c_idxs in tasks:
                for feat_name, x_s, rec_s in (
                    ("snap_psd_core5", x_psd, rec_psd_st),
                    ("snap_dwpli_str_core5", x_str, rec_str_st),
                ):
                    for norm_mode in ("train_z", "subj_center"):
                        res = _eval_snapshot_baseline(
                            x_snap=x_s,
                            rec_mean_s_c_f=rec_s,
                            snap_subj=s_m,
                            snap_cond=c_m,
                            cond_indices=c_idxs,
                            n_subj=n_subj,
                            norm_mode=norm_mode,
                        )
                        snap_rows.append(
                            {
                                "state": state_name,
                                "task": task_name,
                                "feature": feat_name,
                                "norm": norm_mode,
                                **res,
                            }
                        )

        df_snap = pd.DataFrame(snap_rows)
        df_snap.to_csv(out_dir / "baselines_snapshot_loso.csv", index=False)
        print(f"\n=== 4. Снэпшот-уровневый бейзлайн (эталон для ST-GCN, {time.perf_counter() - t2:.1f}с) ===")
        print(
            df_snap.sort_values(["task", "rec_bal_acc"], ascending=[True, False])[
                ["task", "state", "feature", "norm", "n_snaps", "snap_bal_acc", "rec_bal_acc", "chance"]
            ].to_string(index=False)
        )

    print(f"\nСохранено в: {out_dir}")


if __name__ == "__main__":
    main()