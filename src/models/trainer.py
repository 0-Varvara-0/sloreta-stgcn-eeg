from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.stgcn import MiniBrainNetCNN
from src.neuro_atlas import (
    LOBE_ORDER,
    build_roi_masks,
    compute_single_indices,
    compute_transition_indices,
)

BAND_SETS: dict[str, list[str]] = {
    "core5": ["theta", "alpha", "beta1", "beta2", "beta4"],
    "no_beta4": ["theta", "alpha", "beta1", "beta2"],
    "all7": ["delta", "theta", "alpha", "beta1", "beta2", "beta3", "beta4"],
}

ALL_NL_FEATURES: tuple[str, ...] = ("h_ws_morlet", "h_ws_dyadic", "h_pe", "c_mpr")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def triu_to_sym(edges: np.ndarray, n_roi: int, triu_i: np.ndarray, triu_j: np.ndarray) -> np.ndarray:
    out = np.zeros((*edges.shape[:-1], n_roi, n_roi), dtype=np.float32)
    out[..., triu_i, triu_j] = edges
    out[..., triu_j, triu_i] = edges
    return out


def compute_norm_stats(
    mat_tr: np.ndarray,
    psd_tr: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_b = mat_tr.shape[1]
    mat_mu = np.zeros(n_b, dtype=np.float32)
    mat_sd = np.ones(n_b, dtype=np.float32)
    for b in range(n_b):
        vals = mat_tr[:, b, triu_i, triu_j]
        mat_mu[b] = float(vals.mean())
        mat_sd[b] = max(float(vals.std()), 1e-4)
    psd_mu = psd_tr.mean(axis=0).astype(np.float32)
    psd_sd = np.maximum(psd_tr.std(axis=0), 1e-5).astype(np.float32)
    return mat_mu, mat_sd, psd_mu, psd_sd


def build_normative_distributions(
    dw_tr: np.ndarray,
    ps_tr: np.ndarray,
    cond_order: list[str],
    band_names: list[str],
    roi_names: list[str],
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    nl_tr: np.ndarray | None = None,
    nl_names: list[str] | None = None,
) -> dict[str, Any]:
    """Групповые распределения нейрофизиологических и нелинейных индексов по обучающей когорте."""
    n_subj, _, n_bands, _ = dw_tr.shape
    n_roi = len(roi_names)
    masks = build_roi_masks(roi_names, triu_i, triu_j)
    mats = triu_to_sym(dw_tr, n_roi, triu_i, triu_j)
    use_nl = nl_tr is not None and bool(nl_names)

    single_scalars: dict[str, dict[str, torch.Tensor]] = {}
    single_lobe_str: dict[str, torch.Tensor] = {}
    single_lobe_psd: dict[str, torch.Tensor] = {}

    for ci, cname in enumerate(cond_order):
        sc_rows: dict[str, list[float]] = {}
        ls_arr = np.zeros((n_subj, len(LOBE_ORDER), n_bands), dtype=np.float32)
        lp_arr = np.zeros((n_subj, len(LOBE_ORDER), n_bands), dtype=np.float32)
        for s in range(n_subj):
            res = compute_single_indices(
                dw_tr[s, ci], mats[s, ci], ps_tr[s, ci], band_names, masks,
                nl=nl_tr[s, ci] if use_nl else None,
                nl_names=nl_names if use_nl else None,
            )
            for k, v in res["scalars"].items():
                sc_rows.setdefault(k, []).append(v)
            for li, lb in enumerate(LOBE_ORDER):
                for bi, bn in enumerate(band_names):
                    ls_arr[s, li, bi] = res["lobe_strength"][lb][bn]
                    lp_arr[s, li, bi] = res["lobe_psd"][lb][bn]
        single_scalars[cname] = {k: torch.tensor(v, dtype=torch.float32) for k, v in sc_rows.items()}
        single_lobe_str[cname] = torch.from_numpy(ls_arr)
        single_lobe_psd[cname] = torch.from_numpy(lp_arr)

    trans_scalars: dict[str, dict[str, torch.Tensor]] = {}
    trans_lobe_str: dict[str, torch.Tensor] = {}
    trans_lobe_psd: dict[str, torch.Tensor] = {}
    pooled_sc: dict[str, list[float]] = {}
    pooled_ls_list = []
    pooled_lp_list = []

    for ca, cb in [("fon", "own"), ("fon", "other"), ("other", "own")]:
        ia, ib = cond_order.index(ca), cond_order.index(cb)
        key = f"{ca}->{cb}"
        sc_rows = {}
        ls_arr = np.zeros((n_subj, len(LOBE_ORDER), n_bands), dtype=np.float32)
        lp_arr = np.zeros((n_subj, len(LOBE_ORDER), n_bands), dtype=np.float32)
        for s in range(n_subj):
            res = compute_transition_indices(
                dw_tr[s, ia], mats[s, ia], ps_tr[s, ia],
                dw_tr[s, ib], mats[s, ib], ps_tr[s, ib],
                band_names, masks,
                nl_a=nl_tr[s, ia] if use_nl else None,
                nl_b=nl_tr[s, ib] if use_nl else None,
                nl_names=nl_names if use_nl else None,
            )
            for k, v in res["scalars"].items():
                sc_rows.setdefault(k, []).append(v)
                pooled_sc.setdefault(k, []).append(v)
            for li, lb in enumerate(LOBE_ORDER):
                for bi, bn in enumerate(band_names):
                    ls_arr[s, li, bi] = res["lobe_strength_delta"][lb][bn]
                    lp_arr[s, li, bi] = res["lobe_psd_delta"][lb][bn]
        trans_scalars[key] = {k: torch.tensor(v, dtype=torch.float32) for k, v in sc_rows.items()}
        trans_lobe_str[key] = torch.from_numpy(ls_arr)
        trans_lobe_psd[key] = torch.from_numpy(lp_arr)
        pooled_ls_list.append(ls_arr)
        pooled_lp_list.append(lp_arr)

    trans_scalars["__pooled__"] = {k: torch.tensor(v, dtype=torch.float32) for k, v in pooled_sc.items()}
    trans_lobe_str["__pooled__"] = torch.from_numpy(np.concatenate(pooled_ls_list, axis=0))
    trans_lobe_psd["__pooled__"] = torch.from_numpy(np.concatenate(pooled_lp_list, axis=0))

    return {
        "lobe_order": list(LOBE_ORDER),
        "single_scalars": single_scalars,
        "single_lobe_str": single_lobe_str,
        "single_lobe_psd": single_lobe_psd,
        "trans_scalars": trans_scalars,
        "trans_lobe_str": trans_lobe_str,
        "trans_lobe_psd": trans_lobe_psd,
    }


def train_brainnet_ensemble(
    data_path: str | Path = Path("results/phase3b/dynamic_dwpli.npz"),
    out_path: str | Path = Path("artifacts/brainnet_eo_core5.pt"),
    state: str = "EO",
    bands: str = "core5",
    use_psd_feat: bool = True,
    nl_features: list[str] | tuple[str, ...] = (),
    c_e2e: int = 4,
    dropout: float = 0.45,
    lr: float = 5e-3,
    weight_decay: float = 5e-2,
    epochs: int = 80,
    noise_std: float = 0.05,
    seeds: list[int] | None = None,
    holdout_subject: str = "",
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Обучает и сохраняет ансамбль MiniBrainNetCNN (v3) с поддержкой графов + PSD + метрик Россо."""
    data_file = Path(data_path)
    out_file = Path(out_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Датасет не найден: {data_file}")
    if bands not in BAND_SETS:
        raise ValueError(f"Неизвестный набор диапазонов: {bands}. Доступны: {list(BAND_SETS)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    npz = np.load(data_file, allow_pickle=False)
    subjects = [str(s) for s in npz["subjects"]]
    conditions = [str(c) for c in npz["conditions"]]
    band_ids = [str(b) for b in npz["band_ids"]]
    roi_names = [str(r) for r in npz["roi_names"]]
    triu_i = npz["triu_i"].astype(np.int64)
    triu_j = npz["triu_j"].astype(np.int64)
    n_roi = len(roi_names)

    cond_order = ["fon", "other", "own"]
    cond_idxs = [conditions.index(c) for c in cond_order]
    band_names = BAND_SETS[bands]
    b_idx = [band_ids.index(b) for b in band_names]
    st_code = 0 if state.upper() == "EC" else 1

    dwpli_all = npz["rec_dwpli_mean"][:, cond_idxs, st_code][:, :, b_idx, :].astype(np.float32)
    psd_all = npz["rec_psd_mean"][:, cond_idxs, st_code][:, :, b_idx, :].astype(np.float32)

    nl_selected = [str(x).strip() for x in nl_features if str(x).strip()]
    nl_all: np.ndarray | None = None
    if nl_selected:
        if "rec_nl_mean" not in npz or "nl_ids" not in npz:
            raise ValueError(
                "В файле dynamic_dwpli.npz нет нелинейных признаков Россо (rec_nl_mean). "
                "Пересоберите динамический датасет на вкладке «Графы связности»."
            )
        avail_nl = [str(x) for x in npz["nl_ids"]]
        missing = [x for x in nl_selected if x not in avail_nl]
        if missing:
            raise ValueError(f"Признаки {missing} не найдены в датасете (доступны: {avail_nl}).")
        nl_idx = [avail_nl.index(x) for x in nl_selected]
        nl_all = npz["rec_nl_mean"][:, cond_idxs, st_code][:, :, nl_idx, :].astype(np.float32)

    train_mask = np.ones(len(subjects), dtype=bool)
    holdout_subj = holdout_subject.strip()
    if holdout_subj:
        if holdout_subj not in subjects:
            raise ValueError(f"Испытуемый {holdout_subj!r} не найден. Доступны: {subjects}")
        train_mask[subjects.index(holdout_subj)] = False

    train_subjects = [s for s, keep in zip(subjects, train_mask) if keep]
    dw_tr = dwpli_all[train_mask]
    ps_tr = psd_all[train_mask]
    nl_tr = nl_all[train_mask] if nl_all is not None else None

    n_tr_subj, n_classes, n_bands, _ = dw_tr.shape
    mat_tr_sym = triu_to_sym(dw_tr, n_roi, triu_i, triu_j).reshape(n_tr_subj * n_classes, n_bands, n_roi, n_roi)
    psd_tr_flat = ps_tr.reshape(n_tr_subj * n_classes, n_bands, n_roi)
    y_tr = np.tile(np.arange(n_classes, dtype=np.int64), n_tr_subj)

    mat_mu, mat_sd, psd_mu, psd_sd = compute_norm_stats(mat_tr_sym, psd_tr_flat, triu_i, triu_j)
    m_tr_n = ((mat_tr_sym - mat_mu[None, :, None, None]) / mat_sd[None, :, None, None]).astype(np.float32)
    diag = np.arange(n_roi)
    m_tr_n[:, :, diag, diag] = 0.0

    node_parts: list[np.ndarray] = []
    if use_psd_feat:
        node_parts.append(ps_tr)
    if nl_tr is not None:
        node_parts.append(nl_tr)

    if node_parts:
        node_tr = np.concatenate(node_parts, axis=2)  # (N_tr, C, F_node, R)
        n_node_feats = int(node_tr.shape[2])
        node_tr_flat = node_tr.reshape(n_tr_subj * n_classes, n_node_feats, n_roi)
        node_mu = node_tr_flat.mean(axis=0).astype(np.float32)
        node_sd = np.maximum(node_tr_flat.std(axis=0), 1e-5).astype(np.float32)
        p_tr_n = ((node_tr_flat - node_mu[None, :, :]) / node_sd[None, :, :]).astype(np.float32)
        use_psd_mode = 1
    else:
        n_node_feats = 0
        node_mu = np.zeros((0, n_roi), dtype=np.float32)
        node_sd = np.ones((0, n_roi), dtype=np.float32)
        p_tr_n = None
        use_psd_mode = 0

    m_tr_t = torch.from_numpy(m_tr_n).to(device)
    p_tr_t = torch.from_numpy(p_tr_n).to(device) if p_tr_n is not None else None
    y_tr_t = torch.from_numpy(y_tr).to(device)

    ref_edge_mean = dw_tr.mean(axis=0).astype(np.float32)
    ref_edge_sd = np.maximum(dw_tr.std(axis=0), 1e-4).astype(np.float32)
    ref_psd_mean = ps_tr.mean(axis=0).astype(np.float32)
    ref_psd_sd = np.maximum(ps_tr.std(axis=0), 1e-4).astype(np.float32)

    diffs_edge = np.concatenate([dw_tr[:, 1] - dw_tr[:, 0], dw_tr[:, 2] - dw_tr[:, 0], dw_tr[:, 2] - dw_tr[:, 1]], axis=0)
    diffs_psd = np.concatenate([ps_tr[:, 1] - ps_tr[:, 0], ps_tr[:, 2] - ps_tr[:, 0], ps_tr[:, 2] - ps_tr[:, 1]], axis=0)
    ref_delta_edge_sd = np.maximum(diffs_edge.std(axis=0), 1e-4).astype(np.float32)
    ref_delta_psd_sd = np.maximum(diffs_psd.std(axis=0), 1e-4).astype(np.float32)

    ref_stats: dict[str, torch.Tensor] = {
        "edge_mean": torch.from_numpy(ref_edge_mean),
        "edge_sd": torch.from_numpy(ref_edge_sd),
        "psd_mean": torch.from_numpy(ref_psd_mean),
        "psd_sd": torch.from_numpy(ref_psd_sd),
        "delta_edge_sd": torch.from_numpy(ref_delta_edge_sd),
        "delta_psd_sd": torch.from_numpy(ref_delta_psd_sd),
    }
    if nl_tr is not None:
        diffs_nl = np.concatenate(
            [nl_tr[:, 1] - nl_tr[:, 0], nl_tr[:, 2] - nl_tr[:, 0], nl_tr[:, 2] - nl_tr[:, 1]],
            axis=0,
        )
        ref_stats["nl_mean"] = torch.from_numpy(nl_tr.mean(axis=0).astype(np.float32))
        ref_stats["nl_sd"] = torch.from_numpy(np.maximum(nl_tr.std(axis=0), 1e-4).astype(np.float32))
        ref_stats["delta_nl_sd"] = torch.from_numpy(np.maximum(diffs_nl.std(axis=0), 1e-4).astype(np.float32))

    normative = build_normative_distributions(
        dw_tr, ps_tr, cond_order, band_names, roi_names, triu_i, triu_j,
        nl_tr=nl_tr, nl_names=nl_selected if nl_tr is not None else None,
    )

    seed_list = list(range(10)) if not seeds else [int(s) for s in seeds]
    tail_start = max(0, int(epochs) - 10)
    state_dicts = []
    train_probs_sum = np.zeros((len(y_tr), n_classes), dtype=np.float64)

    for idx_s, seed in enumerate(seed_list, 1):
        set_seed(seed)
        model = MiniBrainNetCNN(
            n_bands=n_bands,
            n_classes=n_classes,
            n_roi=n_roi,
            c_e2e=int(c_e2e),
            use_psd=use_psd_mode,
            dropout=float(dropout),
            n_node_feats=n_node_feats,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr) * 0.05)

        for ep in range(int(epochs)):
            model.train()
            opt.zero_grad(set_to_none=True)
            use_noise = float(noise_std) > 0 and ep < tail_start
            m_in = m_tr_t + float(noise_std) * torch.randn_like(m_tr_t) if use_noise else m_tr_t
            if p_tr_t is not None:
                p_in = p_tr_t + float(noise_std) * torch.randn_like(p_tr_t) if use_noise else p_tr_t
            else:
                p_in = None
            loss = F.cross_entropy(model(m_in, p_in), y_tr_t, label_smoothing=0.05)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            train_probs_sum += torch.softmax(model(m_tr_t, p_tr_t), dim=1).cpu().numpy()
        state_dicts.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if progress_cb is not None:
            progress_cb(idx_s, len(seed_list), f"Обучен сид {idx_s}/{len(seed_list)} (seed={seed})")

    train_ens_acc = float((np.argmax(train_probs_sum / len(seed_list), axis=1) == y_tr).mean())

    artifact = {
        "version": 3,
        "arch": "MiniBrainNetCNN",
        "model_config": {
            "n_bands": int(n_bands),
            "n_classes": int(n_classes),
            "n_roi": int(n_roi),
            "c_e2e": int(c_e2e),
            "use_psd": int(use_psd_mode),
            "dropout": float(dropout),
            "n_node_feats": int(n_node_feats),
        },
        "state": state.upper(),
        "band_set": bands,
        "band_names": band_names,
        "use_psd_feat": bool(use_psd_feat),
        "nl_features": list(nl_selected),
        "conditions": cond_order,
        "roi_names": roi_names,
        "triu_i": torch.from_numpy(triu_i),
        "triu_j": torch.from_numpy(triu_j),
        "train_subjects": train_subjects,
        "holdout_subject": holdout_subj,
        "seeds": seed_list,
        "norm_stats": {
            "mat_mu": torch.from_numpy(mat_mu),
            "mat_sd": torch.from_numpy(mat_sd),
            "psd_mu": torch.from_numpy(psd_mu),
            "psd_sd": torch.from_numpy(psd_sd),
            "node_mu": torch.from_numpy(node_mu),
            "node_sd": torch.from_numpy(node_sd),
        },
        "ref_stats": ref_stats,
        "normative": normative,
        "state_dicts": state_dicts,
        "meta": {
            "in_sample_train_acc": round(train_ens_acc, 4),
            "loso_reference": {
                "protocol": "20-subj LOSO, EO, core5, train_z, 10 seeds",
                "ens_3class_bal_acc": 0.45,
                "fon_vs_active_acc": 0.60,
                "p_oof": 0.003,
                "p_retrain_vs_ens": 0.0396,
            },
        },
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, out_file)
    size_kb = out_file.stat().st_size / 1024.0
    elapsed = time.perf_counter() - t0
    return {
        "out_path": str(out_file),
        "size_kb": round(size_kb, 1),
        "n_subjects": len(train_subjects),
        "train_subjects": train_subjects,
        "holdout_subject": holdout_subj,
        "n_seeds": len(seed_list),
        "in_sample_train_acc": round(train_ens_acc, 4),
        "elapsed_sec": round(elapsed, 1),
        "state": state.upper(),
        "band_set": bands,
        "use_psd_feat": bool(use_psd_feat),
        "nl_features": list(nl_selected),
    }