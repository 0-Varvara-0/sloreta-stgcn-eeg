from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.stgcn import MiniBrainNetCNN
from src.neuro_atlas import (
    LOBE_ORDER,
    build_roi_masks,
    compute_single_indices,
    compute_transition_indices,
)

BAND_SETS = {
    "core5": ["theta", "alpha", "beta1", "beta2", "beta4"],
    "no_beta4": ["theta", "alpha", "beta1", "beta2"],
    "all7": ["delta", "theta", "alpha", "beta1", "beta2", "beta3", "beta4"],
}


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


def apply_norm(
    mat: np.ndarray,
    psd: np.ndarray,
    mat_mu: np.ndarray,
    mat_sd: np.ndarray,
    psd_mu: np.ndarray,
    psd_sd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    m_out = (mat - mat_mu[None, :, None, None]) / mat_sd[None, :, None, None]
    diag = np.arange(m_out.shape[-1])
    m_out[:, :, diag, diag] = 0.0
    p_out = (psd - psd_mu[None, :, :]) / psd_sd[None, :, :]
    return m_out.astype(np.float32), p_out.astype(np.float32)


def build_normative_distributions(
    dw_tr: np.ndarray,
    ps_tr: np.ndarray,
    cond_order: list[str],
    band_names: list[str],
    roi_names: list[str],
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> dict[str, object]:
    """Честные групповые распределения нейрофизиологических индексов по обучающей когорте."""
    n_subj, _, n_bands, _ = dw_tr.shape
    n_roi = len(roi_names)
    masks = build_roi_masks(roi_names, triu_i, triu_j)
    mats = triu_to_sym(dw_tr, n_roi, triu_i, triu_j)

    single_scalars: dict[str, dict[str, torch.Tensor]] = {}
    single_lobe_str: dict[str, torch.Tensor] = {}
    single_lobe_psd: dict[str, torch.Tensor] = {}

    for ci, cname in enumerate(cond_order):
        sc_rows: dict[str, list[float]] = {}
        ls_arr = np.zeros((n_subj, len(LOBE_ORDER), n_bands), dtype=np.float32)
        lp_arr = np.zeros((n_subj, len(LOBE_ORDER), n_bands), dtype=np.float32)
        for s in range(n_subj):
            res = compute_single_indices(dw_tr[s, ci], mats[s, ci], ps_tr[s, ci], band_names, masks)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение и заморозка финального ансамбля MiniBrainNetCNN (v2)")
    parser.add_argument("--data", type=Path, default=Path("results/phase3b/dynamic_dwpli.npz"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/brainnet_eo_core5.pt"))
    parser.add_argument("--state", type=str, default="EO", choices=["EC", "EO"])
    parser.add_argument("--bands", type=str, default="core5", choices=list(BAND_SETS.keys()))
    parser.add_argument("--c-e2e", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--holdout-subject", type=str, default="", help="Исключить 1 испытуемого для честной проверки")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    npz = np.load(args.data, allow_pickle=False)
    subjects = [str(s) for s in npz["subjects"]]
    conditions = [str(c) for c in npz["conditions"]]
    band_ids = [str(b) for b in npz["band_ids"]]
    roi_names = [str(r) for r in npz["roi_names"]]
    triu_i = npz["triu_i"].astype(np.int64)
    triu_j = npz["triu_j"].astype(np.int64)
    n_roi = len(roi_names)

    cond_order = ["fon", "other", "own"]
    cond_idxs = [conditions.index(c) for c in cond_order]
    band_names = BAND_SETS[args.bands]
    b_idx = [band_ids.index(b) for b in band_names]
    st_code = 0 if args.state == "EC" else 1

    dwpli_all = npz["rec_dwpli_mean"][:, cond_idxs, st_code][:, :, b_idx, :].astype(np.float32)
    psd_all = npz["rec_psd_mean"][:, cond_idxs, st_code][:, :, b_idx, :].astype(np.float32)

    train_mask = np.ones(len(subjects), dtype=bool)
    holdout_subj = args.holdout_subject.strip()
    if holdout_subj:
        if holdout_subj not in subjects:
            raise ValueError(f"Испытуемый {holdout_subj!r} не найден. Доступны: {subjects}")
        train_mask[subjects.index(holdout_subj)] = False

    train_subjects = [s for s, keep in zip(subjects, train_mask) if keep]
    dw_tr = dwpli_all[train_mask]
    ps_tr = psd_all[train_mask]

    n_tr_subj, n_classes, n_bands, _ = dw_tr.shape
    mat_tr_sym = triu_to_sym(dw_tr, n_roi, triu_i, triu_j).reshape(n_tr_subj * n_classes, n_bands, n_roi, n_roi)
    psd_tr_flat = ps_tr.reshape(n_tr_subj * n_classes, n_bands, n_roi)
    y_tr = np.tile(np.arange(n_classes, dtype=np.int64), n_tr_subj)

    mat_mu, mat_sd, psd_mu, psd_sd = compute_norm_stats(mat_tr_sym, psd_tr_flat, triu_i, triu_j)
    m_tr_n, p_tr_n = apply_norm(mat_tr_sym, psd_tr_flat, mat_mu, mat_sd, psd_mu, psd_sd)

    m_tr_t = torch.from_numpy(m_tr_n).to(device)
    p_tr_t = torch.from_numpy(p_tr_n).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)

    ref_edge_mean = dw_tr.mean(axis=0).astype(np.float32)
    ref_edge_sd = np.maximum(dw_tr.std(axis=0), 1e-4).astype(np.float32)
    ref_psd_mean = ps_tr.mean(axis=0).astype(np.float32)
    ref_psd_sd = np.maximum(ps_tr.std(axis=0), 1e-4).astype(np.float32)

    diffs_edge = np.concatenate([dw_tr[:, 1] - dw_tr[:, 0], dw_tr[:, 2] - dw_tr[:, 0], dw_tr[:, 2] - dw_tr[:, 1]], axis=0)
    diffs_psd = np.concatenate([ps_tr[:, 1] - ps_tr[:, 0], ps_tr[:, 2] - ps_tr[:, 0], ps_tr[:, 2] - ps_tr[:, 1]], axis=0)
    ref_delta_edge_sd = np.maximum(diffs_edge.std(axis=0), 1e-4).astype(np.float32)
    ref_delta_psd_sd = np.maximum(diffs_psd.std(axis=0), 1e-4).astype(np.float32)

    normative = build_normative_distributions(dw_tr, ps_tr, cond_order, band_names, roi_names, triu_i, triu_j)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tail_start = max(0, args.epochs - 10)
    state_dicts = []
    train_probs_sum = np.zeros((len(y_tr), n_classes), dtype=np.float64)

    for seed in seeds:
        set_seed(seed)
        model = MiniBrainNetCNN(
            n_bands=n_bands, n_classes=n_classes, n_roi=n_roi,
            c_e2e=args.c_e2e, use_psd=1, dropout=args.dropout,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

        for ep in range(args.epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            use_noise = args.noise_std > 0 and ep < tail_start
            m_in = m_tr_t + args.noise_std * torch.randn_like(m_tr_t) if use_noise else m_tr_t
            p_in = p_tr_t + args.noise_std * torch.randn_like(p_tr_t) if use_noise else p_tr_t
            loss = F.cross_entropy(model(m_in, p_in), y_tr_t, label_smoothing=0.05)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            train_probs_sum += torch.softmax(model(m_tr_t, p_tr_t), dim=1).cpu().numpy()
        state_dicts.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    train_ens_acc = float((np.argmax(train_probs_sum / len(seeds), axis=1) == y_tr).mean())

    artifact = {
        "version": 2,
        "arch": "MiniBrainNetCNN",
        "model_config": {
            "n_bands": int(n_bands),
            "n_classes": int(n_classes),
            "n_roi": int(n_roi),
            "c_e2e": int(args.c_e2e),
            "use_psd": 1,
            "dropout": float(args.dropout),
        },
        "state": args.state,
        "band_set": args.bands,
        "band_names": band_names,
        "conditions": cond_order,
        "roi_names": roi_names,
        "triu_i": torch.from_numpy(triu_i),
        "triu_j": torch.from_numpy(triu_j),
        "train_subjects": train_subjects,
        "holdout_subject": holdout_subj,
        "seeds": seeds,
        "norm_stats": {
            "mat_mu": torch.from_numpy(mat_mu),
            "mat_sd": torch.from_numpy(mat_sd),
            "psd_mu": torch.from_numpy(psd_mu),
            "psd_sd": torch.from_numpy(psd_sd),
        },
        "ref_stats": {
            "edge_mean": torch.from_numpy(ref_edge_mean),
            "edge_sd": torch.from_numpy(ref_edge_sd),
            "psd_mean": torch.from_numpy(ref_psd_mean),
            "psd_sd": torch.from_numpy(ref_psd_sd),
            "delta_edge_sd": torch.from_numpy(ref_delta_edge_sd),
            "delta_psd_sd": torch.from_numpy(ref_delta_psd_sd),
        },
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.out)
    size_kb = args.out.stat().st_size / 1024.0
    print(
        f"Сохранено: {args.out} ({size_kb:.1f} КБ, v2 с нормативными шкалами) | субъектов: {len(train_subjects)}"
        + (f" (исключён: {holdout_subj})" if holdout_subj else " (все)")
        + f" | сидов: {len(seeds)} | in-sample acc={train_ens_acc:.3f} | {time.perf_counter()-t0:.1f}с"
    )


if __name__ == "__main__":
    main()