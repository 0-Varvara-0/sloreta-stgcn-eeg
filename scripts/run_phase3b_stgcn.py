from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.stgcn import CompactSTGCN, MiniBrainNetCNN, SymEdgeNet

BAND_SETS = {
    "core5": ["theta", "alpha", "beta1", "beta2", "beta4"],
    "no_beta4": ["theta", "alpha", "beta1", "beta2"],
    "all7": ["delta", "theta", "alpha", "beta1", "beta2", "beta3", "beta4"],
}


def triu_to_sym(edges: np.ndarray, n_roi: int, triu_i: np.ndarray, triu_j: np.ndarray) -> np.ndarray:
    out = np.zeros((*edges.shape[:-1], n_roi, n_roi), dtype=np.float32)
    out[..., triu_i, triu_j] = edges
    out[..., triu_j, triu_i] = edges
    return out


def build_norm_adj_from_triu(
    vec: np.ndarray,
    n_roi: int,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    density: float = 0.20,
) -> np.ndarray:
    k_keep = max(1, int(round(density * len(triu_i))))
    top_idx = np.argpartition(vec, -k_keep)[-k_keep:]
    w_vals = np.maximum(vec[top_idx], 0.0)
    adj = np.zeros((n_roi, n_roi), dtype=np.float32)
    adj[triu_i[top_idx], triu_j[top_idx]] = w_vals
    adj[triu_j[top_idx], triu_i[top_idx]] = w_vals
    deg = adj.sum(axis=1)
    inv_sqrt = np.zeros(n_roi, dtype=np.float32)
    pos = deg > 1e-12
    inv_sqrt[pos] = 1.0 / np.sqrt(deg[pos])
    return (adj * inv_sqrt[:, None]) * inv_sqrt[None, :]


def build_snapshot_adj_bank(
    dwpli_sub: np.ndarray,
    n_roi: int,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    density: float = 0.20,
) -> np.ndarray:
    n_s, n_b, _ = dwpli_sub.shape
    bank = np.zeros((n_s, n_b, n_roi, n_roi), dtype=np.float32)
    for i in range(n_s):
        for b in range(n_b):
            bank[i, b] = build_norm_adj_from_triu(dwpli_sub[i, b], n_roi, triu_i, triu_j, density=density)
    return bank


def compute_snapshot_strength(
    dwpli_sub: np.ndarray,
    n_roi: int,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> np.ndarray:
    n_s, n_b, _ = dwpli_sub.shape
    out = np.zeros((n_s, n_b, n_roi), dtype=np.float32)
    denom = float(n_roi - 1)
    for i0 in range(0, n_s, 512):
        i1 = min(n_s, i0 + 512)
        mat = np.zeros((i1 - i0, n_b, n_roi, n_roi), dtype=np.float32)
        mat[:, :, triu_i, triu_j] = dwpli_sub[i0:i1]
        mat[:, :, triu_j, triu_i] = dwpli_sub[i0:i1]
        out[i0:i1] = mat.sum(axis=3) / denom
    return out


def extract_clips(
    snap_subj: np.ndarray,
    snap_cond: np.ndarray,
    snap_block: np.ndarray,
    clip_len: int,
    clip_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Строго внутри одного (subj, cond, block_id) без пересечения границ блоков."""
    clip_snaps, clip_subj, clip_cond = [], [], []
    keys = np.stack([snap_subj, snap_cond, snap_block], axis=1)
    for sj, cd, blk in np.unique(keys, axis=0):
        idxs = np.where((snap_subj == sj) & (snap_cond == cd) & (snap_block == blk))[0]
        idxs.sort()
        n = len(idxs)
        if n < clip_len:
            continue
        for start in range(0, n - clip_len + 1, clip_stride):
            clip_snaps.append(idxs[start : start + clip_len])
            clip_subj.append(int(sj))
            clip_cond.append(int(cd))
    return (
        np.asarray(clip_snaps, dtype=np.int64),
        np.asarray(clip_subj, dtype=np.int64),
        np.asarray(clip_cond, dtype=np.int64),
    )


def get_task_cond_names(task: str) -> list[str]:
    mapping = {
        "3class": ["fon", "other", "own"],
        "other_vs_fon": ["fon", "other"],
        "own_vs_fon": ["fon", "own"],
        "own_vs_other": ["other", "own"],
    }
    if task not in mapping:
        raise ValueError(f"Неизвестная задача: {task}")
    return mapping[task]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def precompute_pair_pools(subj_tr: np.ndarray, y_tr: np.ndarray, n_classes: int) -> list[np.ndarray]:
    pools: list[np.ndarray] = []
    for s in np.unique(subj_tr):
        for c in range(n_classes):
            m = np.where((subj_tr == s) & (y_tr == c))[0]
            if len(m) > 0:
                pools.append(m)
    return pools


def sample_balanced_fast(pools: list[np.ndarray], per_pair: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.concatenate([rng.choice(p, size=per_pair, replace=len(p) < per_pair) for p in pools], axis=0)
    rng.shuffle(idx)
    return idx


def zscore_bandwise_mat(
    m_tr: np.ndarray,
    m_te: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_b = m_tr.shape[1]
    n_roi = m_tr.shape[2]
    diag = np.arange(n_roi)
    out_tr = m_tr.copy()
    out_te = m_te.copy()
    for b in range(n_b):
        vals = m_tr[:, b, triu_i, triu_j]
        mu = float(vals.mean())
        sd = max(float(vals.std()), 1e-4)
        out_tr[:, b] = (m_tr[:, b] - mu) / sd
        out_te[:, b] = (m_te[:, b] - mu) / sd
        out_tr[:, b, diag, diag] = 0.0
        out_te[:, b, diag, diag] = 0.0
    return out_tr, out_te


def zscore_psd(p_tr: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = p_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(p_tr.std(axis=0, keepdims=True), 1e-5)
    return (p_tr - mu) / sd, (p_te - mu) / sd


def within_subj_oof_stats(ens_probs: np.ndarray, n_perm: int = 10000, n_boot: int = 2000) -> dict:
    preds = np.argmax(ens_probs, axis=2)
    n_subj, k_cls = preds.shape
    subj_hits = (preds == np.arange(k_cls)[None, :]).sum(axis=1)
    obs = float(subj_hits.mean() / k_cls)
    rng = np.random.default_rng(42)
    perms = np.asarray(
        [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]] if k_cls == 3 else [[0,1],[1,0]],
        dtype=np.int64,
    )
    hit_table = (preds[:, None, :] == perms[None, :, :]).sum(axis=2)
    choice = rng.integers(0, len(perms), size=(n_perm, n_subj))
    null_acc = hit_table[np.arange(n_subj)[None, :], choice].sum(axis=1) / float(n_subj * k_cls)
    p_oof = float((int((null_acc >= obs - 1e-12).sum()) + 1) / (n_perm + 1))
    b_idx = rng.integers(0, n_subj, size=(n_boot, n_subj))
    b_acc = subj_hits[b_idx].sum(axis=1) / float(n_subj * k_cls)
    ci_lo, ci_hi = np.percentile(b_acc, [2.5, 97.5])
    hist = {f"{h}/{k_cls}": int((subj_hits == h).sum()) for h in range(k_cls, -1, -1)}
    return {"p_oof": p_oof, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "hist": hist}


def build_edge_model(
    model_name: str,
    n_bands: int,
    n_classes: int,
    n_roi: int,
    use_psd: bool | int,
    dropout: float,
) -> nn.Module:
    if model_name == "symedge":
        return SymEdgeNet(n_bands, n_classes, n_roi=n_roi, k_sub=4, use_psd=use_psd, dropout=dropout)
    if model_name == "brainnet":
        return MiniBrainNetCNN(n_bands, n_classes, n_roi=n_roi, c_e2e=4, use_psd=use_psd, dropout=dropout)
    raise ValueError(f"Неизвестная рёберная модель: {model_name}")


def _append_late_fusion(
    summaries: list[dict],
    ens_probs_map: dict[tuple, np.ndarray],
    key_ec: tuple,
    key_eo: tuple,
    subjects: list[str],
    meta: dict,
) -> None:
    if key_ec not in ens_probs_map or key_eo not in ens_probs_map:
        return
    p_fuse = 0.5 * (ens_probs_map[key_ec] + ens_probs_map[key_eo])
    k_cls = p_fuse.shape[1]
    cm_f = np.zeros((k_cls, k_cls), dtype=int)
    yt_f, yp_f = [], []
    for s_i in range(len(subjects)):
        for ck in range(k_cls):
            pr = int(np.argmax(p_fuse[s_i, ck]))
            yt_f.append(ck)
            yp_f.append(pr)
            cm_f[ck, pr] += 1
    acc_f = float(balanced_accuracy_score(yt_f, yp_f))
    print(
        f"   >> Late fusion EC+EO [{meta['model']} | {meta['task']} | {meta['norm']} | {meta['adj_mode']}]: "
        f"{acc_f:.3f} ({int(np.trace(cm_f))}/{int(cm_f.sum())})",
        flush=True,
    )
    summaries.append({
        **meta,
        "state": "EC+EO_fuse",
        "n_clips": -1,
        "clip_bal_mean": np.nan,
        "rec_bal_mean": np.nan,
        "rec_bal_std": np.nan,
        "ens_rec_bal": round(acc_f, 4),
        "n_correct": int(np.trace(cm_f)),
        "n_total": int(cm_f.sum()),
        "gate1_abs": np.nan,
        "gate2_abs": np.nan,
        "elapsed_s": 0.0,
    })


def train_and_eval_stgcn(
    *,
    state_data: dict,
    subjects: list[str],
    conditions: list[str],
    roi_names: list[str],
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    state_name: str,
    task: str,
    norm_mode: str,
    adj_mode: str,
    band_set: str,
    use_strength: bool,
    readout: str,
    gated: bool,
    init_gate: float,
    noise_std: float,
    c_hid: int,
    k_t: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    per_pair: int,
    density: float,
    seeds: list[int],
    device: torch.device,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    cond_names = get_task_cond_names(task)
    cond_idxs = [conditions.index(c) for c in cond_names]
    n_classes = len(cond_idxs)
    n_subj = len(subjects)
    n_roi = len(roi_names)
    n_bands = state_data["x_psd"].shape[1]

    keep = np.isin(state_data["clip_cond"], cond_idxs)
    cmap = {orig: i for i, orig in enumerate(cond_idxs)}
    clip_snaps_base = state_data["clip_snaps"][keep].copy()
    clip_subj = state_data["clip_subj"][keep]
    clip_y = np.asarray([cmap[int(c)] for c in state_data["clip_cond"][keep]], dtype=np.int64)
    n_clips = len(clip_y)

    x_snap_psd = state_data["x_psd"].copy()
    if norm_mode == "subj_center":
        x_snap_psd -= state_data["rec_psd_mean"].mean(axis=1)[state_data["snap_subj"]]

    if use_strength:
        x_snap_str = state_data["x_str"].copy()
        if norm_mode == "subj_center":
            x_snap_str -= state_data["rec_str_mean"].mean(axis=1)[state_data["snap_subj"]]
        x_snap_raw = np.concatenate([x_snap_psd, x_snap_str], axis=1)
    else:
        x_snap_raw = x_snap_psd

    adj_bank_gpu = None
    if adj_mode in ("dynamic", "shuffled_time"):
        adj_bank_gpu = torch.from_numpy(state_data["adj_bank"]).to(device)

    oof_rec_probs_seeds = np.zeros((len(seeds), n_subj, n_classes, n_classes), dtype=np.float64)
    seed_rec_accs, seed_clip_accs, oof_rows = [], [], []
    g1_list, g2_list = [], []
    roi_attn_acc = np.zeros(n_roi, dtype=np.float64)
    n_attn_models = 0
    t_start = time.perf_counter()

    for s_idx, seed in enumerate(seeds):
        set_seed(seed)
        rng = np.random.default_rng(seed * 1000 + 17)
        s_t0 = time.perf_counter()

        cs_use = clip_snaps_base.copy()
        if adj_mode == "shuffled_time":
            for i in range(n_clips):
                rng.shuffle(cs_use[i])

        clip_preds = np.empty(n_clips, dtype=np.int64)
        rec_true, rec_pred = [], []

        for s_te in range(n_subj):
            tr_idx = np.where(clip_subj != s_te)[0]
            te_idx = np.where(clip_subj == s_te)[0]

            x_tr_clips = x_snap_raw[cs_use[tr_idx]].transpose(0, 2, 1, 3)
            x_te_clips = x_snap_raw[cs_use[te_idx]].transpose(0, 2, 1, 3)

            pairs = clip_subj[tr_idx] * n_classes + clip_y[tr_idx]
            uniq_p, cnt_p = np.unique(pairs, return_counts=True)
            cnt_lut = dict(zip(uniq_p.tolist(), cnt_p.tolist()))
            w_tr = np.asarray([1.0 / cnt_lut[int(p)] for p in pairs], dtype=np.float64)
            w_tr /= w_tr.sum()

            mu = np.tensordot(w_tr, x_tr_clips.mean(axis=2), axes=(0, 0)).astype(np.float32)
            var = np.tensordot(w_tr, ((x_tr_clips - mu[None, :, None, :]) ** 2).mean(axis=2), axes=(0, 0)).astype(np.float32)
            sd = np.sqrt(np.maximum(var, 1e-12))
            sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)

            x_tr_t = torch.from_numpy((x_tr_clips - mu[None, :, None, :]) / sd[None, :, None, :]).to(device)
            x_te_t = torch.from_numpy((x_te_clips - mu[None, :, None, :]) / sd[None, :, None, :]).to(device)
            y_tr_np = clip_y[tr_idx]
            y_tr_t = torch.from_numpy(y_tr_np).to(device)
            pools = precompute_pair_pools(clip_subj[tr_idx], y_tr_np, n_classes)

            static_adj_t = None
            if adj_mode == "static_train":
                tr_subjs = [k for k in range(n_subj) if k != s_te]
                mean_dw = state_data["rec_dwpli_mean"][tr_subjs][:, cond_idxs].mean(axis=(0, 1))
                st_np = np.stack(
                    [build_norm_adj_from_triu(mean_dw[b], n_roi, triu_i, triu_j, density=density) for b in range(n_bands)],
                    axis=0,
                )
                static_adj_t = torch.from_numpy(st_np).to(device)
            elif adj_mode == "identity":
                static_adj_t = torch.zeros((n_bands, n_roi, n_roi), dtype=torch.float32, device=device)

            tr_snaps_t = torch.from_numpy(cs_use[tr_idx]).to(device)
            te_snaps_t = torch.from_numpy(cs_use[te_idx]).to(device)

            model = CompactSTGCN(
                n_bands=n_bands, n_classes=n_classes, n_roi=n_roi,
                c_hid=c_hid, k_t=k_t, dropout=dropout,
                use_strength=use_strength, readout=readout,
                gated=gated, init_gate=init_gate,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

            tail_start = max(0, epochs - 5)
            probs_te_accum = np.zeros((len(te_idx), n_classes), dtype=np.float64)
            attn_te_accum = np.zeros(n_roi, dtype=np.float64)
            n_tail = 0

            for ep in range(epochs):
                model.train()
                ep_order = sample_balanced_fast(pools, per_pair, rng)
                for i0 in range(0, len(ep_order), batch_size):
                    b_loc = ep_order[i0 : i0 + batch_size]
                    if len(b_loc) < 2:
                        continue
                    b_idx = torch.from_numpy(b_loc).to(device)
                    xb = x_tr_t[b_idx]
                    if noise_std > 0:
                        xb = xb + noise_std * torch.randn_like(xb)
                    yb = y_tr_t[b_idx]
                    if adj_mode in ("dynamic", "shuffled_time"):
                        ab = adj_bank_gpu[tr_snaps_t[b_idx]].permute(0, 2, 1, 3, 4)
                    else:
                        ab = static_adj_t[None, :, None, :, :].expand(len(b_loc), -1, xb.shape[2], -1, -1)

                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb, ab), yb, label_smoothing=0.05)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= tail_start:
                    model.eval()
                    with torch.no_grad():
                        if adj_mode in ("dynamic", "shuffled_time"):
                            ab_te = adj_bank_gpu[te_snaps_t].permute(0, 2, 1, 3, 4)
                        else:
                            ab_te = static_adj_t[None, :, None, :, :].expand(len(te_idx), -1, x_te_t.shape[2], -1, -1)
                        logits_te, alpha_te = model(x_te_t, ab_te, return_attn=True)
                        probs_te_accum += torch.softmax(logits_te, dim=1).cpu().numpy()
                        attn_te_accum += alpha_te.mean(dim=0).cpu().numpy()
                        n_tail += 1

            g1, g2 = model.get_gate_stats()
            if g1 is not None and g2 is not None:
                g1_list.append(g1)
                g2_list.append(g2)

            probs_te = probs_te_accum / max(n_tail, 1)
            clip_preds[te_idx] = np.argmax(probs_te, axis=1)
            roi_attn_acc += attn_te_accum / max(n_tail, 1)
            n_attn_models += 1

            y_te = clip_y[te_idx]
            for ck in range(n_classes):
                p_rec = probs_te[y_te == ck].mean(axis=0)
                oof_rec_probs_seeds[s_idx, s_te, ck] = p_rec
                rec_true.append(ck)
                rec_pred.append(int(np.argmax(p_rec)))
                row = {
                    "model": "stgcn_gated" if gated else "stgcn", "level": "clip",
                    "seed": seed, "task": task, "state": state_name, "norm": norm_mode,
                    "adj_mode": adj_mode, "bands": band_set, "use_strength": use_strength,
                    "use_psd": True, "subject": subjects[s_te], "cond": cond_names[ck],
                    "y_true": ck, "pred": int(np.argmax(p_rec)),
                }
                for j in range(n_classes):
                    row[f"p_{j}"] = float(p_rec[j])
                oof_rows.append(row)

        sc_clip = float(balanced_accuracy_score(clip_y, clip_preds))
        sc_rec = float(balanced_accuracy_score(rec_true, rec_pred))
        seed_clip_accs.append(sc_clip)
        seed_rec_accs.append(sc_rec)
        print(
            f"    seed={seed} [{task} | {state_name} | {adj_mode}] clip={sc_clip:.3f} rec={sc_rec:.3f} ({time.perf_counter()-s_t0:.1f}s)",
            flush=True,
        )

    ens_probs = oof_rec_probs_seeds.mean(axis=0)
    ens_true, ens_pred = [], []
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for s_te in range(n_subj):
        for ck in range(n_classes):
            pr = int(np.argmax(ens_probs[s_te, ck]))
            ens_true.append(ck)
            ens_pred.append(pr)
            cm[ck, pr] += 1
    ens_rec_acc = float(balanced_accuracy_score(ens_true, ens_pred))
    elapsed = time.perf_counter() - t_start

    n_params = sum(
        p.numel()
        for p in CompactSTGCN(
            n_bands=n_bands, n_classes=n_classes, n_roi=n_roi,
            c_hid=c_hid, k_t=k_t, dropout=dropout,
            use_strength=use_strength, readout=readout,
            gated=gated, init_gate=init_gate,
        ).parameters()
    )
    model_tag = "stgcn_gated" if gated else "stgcn"
    summary = {
        "model": model_tag, "level": "clip", "task": task, "state": state_name,
        "norm": norm_mode, "adj_mode": adj_mode, "bands": band_set,
        "use_strength": use_strength, "use_psd": True, "readout": readout,
        "c_hid": c_hid, "n_params": n_params, "n_clips": n_clips,
        "clip_bal_mean": round(float(np.mean(seed_clip_accs)), 4),
        "rec_bal_mean": round(float(np.mean(seed_rec_accs)), 4),
        "rec_bal_std": round(float(np.std(seed_rec_accs)), 4),
        "ens_rec_bal": round(ens_rec_acc, 4),
        "n_correct": int(np.trace(cm)), "n_total": int(cm.sum()),
        "gate1_abs": round(float(np.mean(g1_list)), 4) if g1_list else np.nan,
        "gate2_abs": round(float(np.mean(g2_list)), 4) if g2_list else np.nan,
        "elapsed_s": round(elapsed, 1),
    }

    g_info = f" | gates=({summary['gate1_abs']:.3f},{summary['gate2_abs']:.3f})" if g1_list else ""
    print(
        f"[{model_tag:11s} | {task:12s} | {state_name:5s} | {norm_mode:11s} | {adj_mode:13s} | {band_set:8s} | str={int(use_strength)}] "
        f"clip={summary['clip_bal_mean']:.3f} | rec_mean={summary['rec_bal_mean']:.3f}±{summary['rec_bal_std']:.3f} | "
        f"ens={summary['ens_rec_bal']:.3f} ({summary['n_correct']}/{summary['n_total']}) | {n_params}p{g_info} | {elapsed:.1f}s",
        flush=True,
    )
    if task == "3class":
        print(f"   CM {cond_names}: {cm.tolist()}", flush=True)
    if readout == "roi_attn" and n_attn_models > 0:
        mean_attn = roi_attn_acc / n_attn_models
        top_r = np.argsort(mean_attn)[::-1][:5]
        print("   Top-5 attn ROI:", [(roi_names[i], round(float(mean_attn[i]), 3)) for i in top_r], flush=True)

    return summary, pd.DataFrame(oof_rows), ens_probs


def train_and_eval_edge_rec(
    *,
    model_name: str,
    mat_s_c: np.ndarray,
    psd_s_c: np.ndarray,
    subjects: list[str],
    conditions: list[str],
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    state_name: str,
    task: str,
    norm_mode: str,
    band_set: str,
    use_psd: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    noise_std: float,
    seeds: list[int],
    device: torch.device,
    retrain_perms: int = 0,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    cond_names = get_task_cond_names(task)
    cond_idxs = [conditions.index(c) for c in cond_names]
    n_classes = len(cond_idxs)
    n_subj, _, n_bands, n_roi, _ = mat_s_c.shape

    m_all = mat_s_c.copy()
    p_all = psd_s_c.copy()
    if norm_mode == "subj_center":
        m_all -= m_all.mean(axis=1, keepdims=True)
        p_all -= p_all.mean(axis=1, keepdims=True)

    m_flat = m_all[:, cond_idxs].reshape(n_subj * n_classes, n_bands, n_roi, n_roi)
    p_flat = p_all[:, cond_idxs].reshape(n_subj * n_classes, n_bands, n_roi)
    subj_ids = np.repeat(np.arange(n_subj), n_classes)
    y_all = np.tile(np.arange(n_classes), n_subj)

    t0 = time.perf_counter()
    oof_rec_probs = np.zeros((len(seeds), n_subj, n_classes, n_classes), dtype=np.float64)
    seed_accs, oof_rows = [], []

    need_psd = int(use_psd) in (1, 2)
    pre_folds = []
    for s_te in range(n_subj):
        tr = subj_ids != s_te
        te = ~tr
        m_tr_n, m_te_n = zscore_bandwise_mat(m_flat[tr], m_flat[te], triu_i, triu_j)
        p_tr_n, p_te_n = zscore_psd(p_flat[tr], p_flat[te])
        pre_folds.append((
            tr, te,
            torch.from_numpy(m_tr_n).to(device), torch.from_numpy(m_te_n).to(device),
            torch.from_numpy(p_tr_n).to(device) if need_psd else None,
            torch.from_numpy(p_te_n).to(device) if need_psd else None,
        ))

    def _run_loso_once(y_vec: np.ndarray, seed_val: int) -> np.ndarray:
        set_seed(seed_val)
        probs_out = np.zeros((n_subj, n_classes, n_classes), dtype=np.float64)
        tail_start = max(0, epochs - 10)
        for s_te, (tr, te, m_tr_t, m_te_t, p_tr_t, p_te_t) in enumerate(pre_folds):
            y_tr_t = torch.from_numpy(y_vec[tr]).to(device)
            model = build_edge_model(model_name, n_bands, n_classes, n_roi, use_psd=use_psd, dropout=dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            tail_p = np.zeros((n_classes, n_classes), dtype=np.float64)
            tail_n = 0
            for ep in range(epochs):
                model.train()
                opt.zero_grad(set_to_none=True)
                use_noise = noise_std > 0 and ep < tail_start
                m_in = m_tr_t + noise_std * torch.randn_like(m_tr_t) if use_noise else m_tr_t
                p_in = (p_tr_t + noise_std * torch.randn_like(p_tr_t)) if (need_psd and use_noise) else p_tr_t
                loss = F.cross_entropy(model(m_in, p_in), y_tr_t, label_smoothing=0.05)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                if ep >= tail_start:
                    model.eval()
                    with torch.no_grad():
                        tail_p += torch.softmax(model(m_te_t, p_te_t), dim=1).cpu().numpy()
                        tail_n += 1
            probs_out[s_te] = tail_p / max(tail_n, 1)
        return probs_out

    for s_idx, seed in enumerate(seeds):
        pr_all = _run_loso_once(y_all, seed)
        oof_rec_probs[s_idx] = pr_all
        preds = np.argmax(pr_all, axis=2).reshape(-1)
        for s_te in range(n_subj):
            for ck in range(n_classes):
                row = {
                    "model": model_name, "level": "rec", "seed": seed, "task": task,
                    "state": state_name, "norm": norm_mode, "adj_mode": "edges",
                    "bands": band_set, "use_strength": False, "use_psd": int(use_psd),
                    "subject": subjects[s_te], "cond": cond_names[ck],
                    "y_true": ck, "pred": int(np.argmax(pr_all[s_te, ck])),
                }
                for j in range(n_classes):
                    row[f"p_{j}"] = float(pr_all[s_te, ck, j])
                oof_rows.append(row)
        seed_accs.append(float(balanced_accuracy_score(y_all, preds)))

    ens_probs = oof_rec_probs.mean(axis=0)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    yt_e, yp_e = [], []
    for s_i in range(n_subj):
        for ck in range(n_classes):
            pr_i = int(np.argmax(ens_probs[s_i, ck]))
            yt_e.append(ck)
            yp_e.append(pr_i)
            cm[ck, pr_i] += 1
    ens_acc = float(balanced_accuracy_score(yt_e, yp_e))
    st = within_subj_oof_stats(ens_probs)
    p_retrain = np.nan
    if retrain_perms > 0:
        t_perm = time.perf_counter()
        rng_p = np.random.default_rng(12345)
        null_accs = []
        for pi in range(retrain_perms):
            y_perm = np.concatenate([rng_p.permutation(n_classes) for _ in range(n_subj)])
            pr_p = _run_loso_once(y_perm, seed_val=10000 + pi)
            null_accs.append(float(balanced_accuracy_score(y_perm, np.argmax(pr_p, axis=2).reshape(-1))))
            if (pi + 1) % 25 == 0 or (pi + 1) == retrain_perms:
                print(f"    retrain_perm {pi+1}/{retrain_perms}: null_mean={np.mean(null_accs):.3f} ({time.perf_counter()-t_perm:.1f}s)", flush=True)
        obs_1seed = float(np.mean(seed_accs))
        p_retrain = float((int((np.asarray(null_accs) >= obs_1seed - 1e-12).sum()) + 1) / (retrain_perms + 1))
        p_retrain_ens = float((int((np.asarray(null_accs) >= ens_acc - 1e-12).sum()) + 1) / (retrain_perms + 1))
        print(
            f"   >> Retrain perm (n={retrain_perms}, null={np.mean(null_accs):.3f}±{np.std(null_accs):.3f}): "
            f"p_vs_rec_mean={p_retrain:.4f}, p_vs_ens={p_retrain_ens:.4f}",
            flush=True,
        )

    n_params = sum(p.numel() for p in build_edge_model(model_name, n_bands, n_classes, n_roi, use_psd, dropout).parameters())
    summary = {
        "model": model_name, "level": "rec", "task": task, "state": state_name,
        "norm": norm_mode, "adj_mode": "edges", "bands": band_set,
        "use_strength": False, "use_psd": int(use_psd), "readout": "edge_pool",
        "c_hid": 4, "n_params": n_params, "n_clips": n_subj * n_classes,
        "clip_bal_mean": np.nan, "rec_bal_mean": round(float(np.mean(seed_accs)), 4),
        "rec_bal_std": round(float(np.std(seed_accs)), 4), "ens_rec_bal": round(ens_acc, 4),
        "n_correct": int(np.trace(cm)), "n_total": int(cm.sum()),
        "p_oof": round(st["p_oof"], 4), "ci_lo": round(st["ci_lo"], 4), "ci_hi": round(st["ci_hi"], 4),
        "p_retrain": round(p_retrain, 4) if not np.isnan(p_retrain) else np.nan,
        "gate1_abs": np.nan, "gate2_abs": np.nan, "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[{model_name:11s} | rec  | {task:12s} | {state_name:5s} | {norm_mode:11s} | {band_set:8s} | psd={int(use_psd)}] "
        f"rec_mean={summary['rec_bal_mean']:.3f}±{summary['rec_bal_std']:.3f} | "
        f"ens={summary['ens_rec_bal']:.3f} ({summary['n_correct']}/{summary['n_total']}) | "
        f"95%CI=[{st['ci_lo']:.3f},{st['ci_hi']:.3f}] p_oof={st['p_oof']:.4f} | {n_params}p | {summary['elapsed_s']:.1f}s",
        flush=True,
    )
    print(f"   Subj hits: {st['hist']}" + (f" | CM {cond_names}: {cm.tolist()}" if task == "3class" else ""), flush=True)
    return summary, pd.DataFrame(oof_rows), ens_probs


def train_and_eval_edge_clip(
    *,
    model_name: str,
    state_data: dict,
    subjects: list[str],
    conditions: list[str],
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    state_name: str,
    task: str,
    norm_mode: str,
    band_set: str,
    use_psd: bool,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    per_pair: int,
    noise_std: float,
    seeds: list[int],
    device: torch.device,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    cond_names = get_task_cond_names(task)
    cond_idxs = [conditions.index(c) for c in cond_names]
    n_classes = len(cond_idxs)
    n_subj = len(subjects)
    n_roi = state_data["x_psd"].shape[2]
    n_bands = state_data["x_psd"].shape[1]

    keep = np.isin(state_data["clip_cond"], cond_idxs)
    cmap = {orig: i for i, orig in enumerate(cond_idxs)}
    s_k = state_data["clip_subj"][keep]
    y_k = np.asarray([cmap[int(c)] for c in state_data["clip_cond"][keep]], dtype=np.int64)
    m_k = state_data["mat_clip"][keep].copy()
    p_k = state_data["psd_clip"][keep].copy()
    if norm_mode == "subj_center":
        m_k -= state_data["rec_mat_base"][s_k]
        p_k -= state_data["rec_psd_base"][s_k]

    t0 = time.perf_counter()
    oof_rec_probs = np.zeros((len(seeds), n_subj, n_classes, n_classes), dtype=np.float64)
    seed_clip_accs, seed_rec_accs, oof_rows = [], [], []

    for s_idx, seed in enumerate(seeds):
        set_seed(seed)
        rng = np.random.default_rng(seed * 1000 + 31)
        clip_preds = np.empty_like(y_k)
        rec_t, rec_p = [], []

        for s_te in range(n_subj):
            tr_idx = np.where(s_k != s_te)[0]
            te_idx = np.where(s_k == s_te)[0]
            m_tr_n, m_te_n = zscore_bandwise_mat(m_k[tr_idx], m_k[te_idx], triu_i, triu_j)
            p_tr_n, p_te_n = zscore_psd(p_k[tr_idx], p_k[te_idx])
            m_tr_t = torch.from_numpy(m_tr_n).to(device)
            m_te_t = torch.from_numpy(m_te_n).to(device)
            need_psd = int(use_psd) in (1, 2)
            p_tr_t = torch.from_numpy(p_tr_n).to(device) if need_psd else None
            p_te_t = torch.from_numpy(p_te_n).to(device) if need_psd else None
            y_tr_np = y_k[tr_idx]
            y_tr_t = torch.from_numpy(y_tr_np).to(device)
            pools = precompute_pair_pools(s_k[tr_idx], y_tr_np, n_classes)

            model = build_edge_model(model_name, n_bands, n_classes, n_roi, use_psd=use_psd, dropout=dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

            tail_start = max(0, epochs - 5)
            tail_p = np.zeros((len(te_idx), n_classes), dtype=np.float64)
            tail_n = 0
            for ep in range(epochs):
                model.train()
                order = sample_balanced_fast(pools, per_pair, rng)
                for i0 in range(0, len(order), batch_size):
                    b_loc = order[i0 : i0 + batch_size]
                    if len(b_loc) < 2:
                        continue
                    bi_t = torch.from_numpy(b_loc).to(device)
                    mb = m_tr_t[bi_t]
                    pb = p_tr_t[bi_t] if need_psd else None
                    if noise_std > 0:
                        mb = mb + noise_std * torch.randn_like(mb)
                        if use_psd:
                            pb = pb + noise_std * torch.randn_like(pb)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(mb, pb), y_tr_t[bi_t], label_smoothing=0.05)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep >= tail_start:
                    model.eval()
                    with torch.no_grad():
                        tail_p += torch.softmax(model(m_te_t, p_te_t), dim=1).cpu().numpy()
                        tail_n += 1

            pr = tail_p / max(tail_n, 1)
            clip_preds[te_idx] = np.argmax(pr, axis=1)
            yte = y_k[te_idx]
            for ck in range(n_classes):
                pm = pr[yte == ck].mean(axis=0)
                oof_rec_probs[s_idx, s_te, ck] = pm
                rec_t.append(ck)
                rec_p.append(int(np.argmax(pm)))
                row = {
                    "model": model_name, "level": "clip", "seed": seed, "task": task,
                    "state": state_name, "norm": norm_mode, "adj_mode": "edges",
                    "bands": band_set, "use_strength": False, "use_psd": use_psd,
                    "subject": subjects[s_te], "cond": cond_names[ck],
                    "y_true": ck, "pred": int(np.argmax(pm)),
                }
                for j in range(n_classes):
                    row[f"p_{j}"] = float(pm[j])
                oof_rows.append(row)

        seed_clip_accs.append(float(balanced_accuracy_score(y_k, clip_preds)))
        seed_rec_accs.append(float(balanced_accuracy_score(rec_t, rec_p)))

    ens_probs = oof_rec_probs.mean(axis=0)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    yt_e, yp_e = [], []
    for s_i in range(n_subj):
        for ck in range(n_classes):
            pr_i = int(np.argmax(ens_probs[s_i, ck]))
            yt_e.append(ck)
            yp_e.append(pr_i)
            cm[ck, pr_i] += 1
    ens_acc = float(balanced_accuracy_score(yt_e, yp_e))
    n_params = sum(p.numel() for p in build_edge_model(model_name, n_bands, n_classes, n_roi, use_psd, dropout).parameters())
    summary = {
        "model": model_name, "level": "clip", "task": task, "state": state_name,
        "norm": norm_mode, "adj_mode": "edges", "bands": band_set,
        "use_strength": False, "use_psd": use_psd, "readout": "edge_pool",
        "c_hid": 4, "n_params": n_params, "n_clips": len(y_k),
        "clip_bal_mean": round(float(np.mean(seed_clip_accs)), 4),
        "rec_bal_mean": round(float(np.mean(seed_rec_accs)), 4),
        "rec_bal_std": round(float(np.std(seed_rec_accs)), 4),
        "ens_rec_bal": round(ens_acc, 4),
        "n_correct": int(np.trace(cm)), "n_total": int(cm.sum()),
        "gate1_abs": np.nan, "gate2_abs": np.nan, "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[{model_name:11s} | clip | {task:12s} | {state_name:5s} | {norm_mode:11s} | {band_set:8s} | psd={int(use_psd)}] "
        f"clip={summary['clip_bal_mean']:.3f} | rec_mean={summary['rec_bal_mean']:.3f}±{summary['rec_bal_std']:.3f} | "
        f"ens={summary['ens_rec_bal']:.3f} ({summary['n_correct']}/{summary['n_total']}) | {n_params}p | {summary['elapsed_s']:.1f}s",
        flush=True,
    )
    if task == "3class":
        print(f"   CM {cond_names}: {cm.tolist()}", flush=True)
    return summary, pd.DataFrame(oof_rows), ens_probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3b: CompactSTGCN / GatedSTGCN / Edge nets LOSO evaluation")
    parser.add_argument("--data", type=Path, default=Path("results/phase3b/dynamic_dwpli.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3b_stgcn"))
    parser.add_argument("--model", type=str, default="stgcn", choices=["stgcn", "symedge", "brainnet"])
    parser.add_argument("--level", type=str, default="clip", choices=["clip", "rec"])
    parser.add_argument("--states", type=str, default="EO,EC")
    parser.add_argument("--tasks", type=str, default="3class,own_vs_other")
    parser.add_argument("--norms", type=str, default="subj_center,train_z")
    parser.add_argument("--adj-modes", type=str, default="dynamic,static_train,identity")
    parser.add_argument("--bands", type=str, default="core5", choices=list(BAND_SETS.keys()))
    parser.add_argument("--use-strength", action="store_true")
    parser.add_argument("--gated", action="store_true")
    parser.add_argument("--init-gate", type=float, default=0.05)
    parser.add_argument("--psd-modes", type=str, default="0,1", help="Для symedge/brainnet: 0=edges, 1=edges+PSD, 2=PSD-only")
    parser.add_argument("--retrain-perms", type=int, default=0, help="Полный пермутационный тест (retrain) для --level rec")
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--readout", type=str, default="roi_attn", choices=["mean", "roi_attn"])
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--clip-stride", type=int, default=2)
    parser.add_argument("--density", type=float, default=0.20)
    parser.add_argument("--c-hid", type=int, default=16)
    parser.add_argument("--k-t", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--per-pair", type=int, default=20)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--tag", type=str, default="main")
    args = parser.parse_args()

    if args.model == "stgcn" and args.level != "clip":
        raise ValueError("model=stgcn работает только с --level clip")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    npz = np.load(args.data, allow_pickle=False)
    subjects = [str(s) for s in npz["subjects"]]
    conditions = [str(c) for c in npz["conditions"]]
    band_ids = [str(b) for b in npz["band_ids"]]
    roi_names = [str(r) for r in npz["roi_names"]]
    triu_i = npz["triu_i"].astype(np.int64)
    triu_j = npz["triu_j"].astype(np.int64)
    n_roi = len(roi_names)

    b_idx = [band_ids.index(b) for b in BAND_SETS[args.bands]]
    states = [s.strip() for s in args.states.split(",") if s.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    norms = [n.strip() for n in args.norms.split(",") if n.strip()]
    adj_modes = [a.strip() for a in args.adj_modes.split(",") if a.strip()]
    psd_modes = [int(x.strip()) for x in args.psd_modes.split(",") if x.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    rec_psd_all = npz["rec_psd_mean"][:, :, :, b_idx, :].astype(np.float32)
    rec_dwpli_all = npz["rec_dwpli_mean"][:, :, :, b_idx, :].astype(np.float32)
    rec_str_all = npz["rec_strength_mean"][:, :, :, b_idx, :].astype(np.float32)

    summaries, oof_dfs = [], []
    ens_probs_map: dict[tuple, np.ndarray] = {}

    if args.level == "rec":
        state_mats = {}
        state_psds = {}
        for st_name in states:
            if st_name == "EC":
                state_mats[st_name] = triu_to_sym(rec_dwpli_all[:, :, 0], n_roi, triu_i, triu_j)
                state_psds[st_name] = rec_psd_all[:, :, 0]
            elif st_name == "EO":
                state_mats[st_name] = triu_to_sym(rec_dwpli_all[:, :, 1], n_roi, triu_i, triu_j)
                state_psds[st_name] = rec_psd_all[:, :, 1]
            elif st_name == "EC-EO":
                state_mats[st_name] = triu_to_sym(rec_dwpli_all[:, :, 0] - rec_dwpli_all[:, :, 1], n_roi, triu_i, triu_j)
                state_psds[st_name] = rec_psd_all[:, :, 0] - rec_psd_all[:, :, 1]
            else:
                raise ValueError(f"Неизвестное состояние: {st_name}")

        for task in tasks:
            for norm_mode in norms:
                for use_psd in psd_modes:
                    for st_name in states:
                        s, o, p = train_and_eval_edge_rec(
                            model_name=args.model, mat_s_c=state_mats[st_name], psd_s_c=state_psds[st_name],
                            subjects=subjects, conditions=conditions, triu_i=triu_i, triu_j=triu_j,
                            state_name=st_name, task=task, norm_mode=norm_mode, band_set=args.bands,
                            use_psd=use_psd, dropout=args.dropout, epochs=args.epochs, lr=args.lr,
                            weight_decay=args.weight_decay, noise_std=args.noise_std, seeds=seeds, device=device,
                            retrain_perms=args.retrain_perms,
                        )
                        summaries.append(s)
                        oof_dfs.append(o)
                        ens_probs_map[(task, norm_mode, use_psd, st_name)] = p
                    _append_late_fusion(
                        summaries, ens_probs_map,
                        (task, norm_mode, use_psd, "EC"), (task, norm_mode, use_psd, "EO"),
                        subjects,
                        {"model": args.model, "level": "rec", "task": task, "norm": norm_mode, "adj_mode": "edges",
                         "bands": args.bands, "use_strength": False, "use_psd": use_psd, "readout": "edge_pool",
                         "c_hid": 4, "n_params": summaries[-1]["n_params"]},
                    )
    else:
        snap_state = npz["snap_state"]
        snap_subj = npz["snap_subj_idx"]
        snap_cond = npz["snap_cond_idx"]
        snap_block = npz["snap_block_id"]
        log_psd_all = npz["log_psd"]
        dwpli_all = npz["dwpli"]

        state_cache: dict[str, dict] = {}
        for st_name in states:
            if st_name not in ("EC", "EO"):
                raise ValueError(f"Для --level clip допустимы только EC/EO, получено: {st_name}")
            st_code = 0 if st_name == "EC" else 1
            m = snap_state == st_code
            t0 = time.perf_counter()
            dw_sub = dwpli_all[m][:, b_idx, :].astype(np.float32)
            x_psd = log_psd_all[m][:, b_idx, :].astype(np.float32)
            x_str = compute_snapshot_strength(dw_sub, n_roi, triu_i, triu_j) if (args.model == "stgcn" and args.use_strength) else None
            s_sub = snap_subj[m].astype(np.int64)
            c_sub = snap_cond[m].astype(np.int64)
            b_sub = snap_block[m].astype(np.int64)
            clip_snaps, clip_subj, clip_cond = extract_clips(s_sub, c_sub, b_sub, args.clip_len, args.clip_stride)

            cnt_vals = np.asarray([
                int(((clip_subj == sj) & (clip_cond == cd)).sum())
                for sj in range(len(subjects)) for cd in range(len(conditions))
            ])
            print(
                f"Подготовка {st_name}: снэпшотов={int(m.sum())}, клипов(T={args.clip_len}, stride={args.clip_stride})={len(clip_snaps)} | "
                f"на запись min/med/max={cnt_vals.min()}/{np.median(cnt_vals):.0f}/{cnt_vals.max()} | нулей={(cnt_vals==0).sum()}/{len(cnt_vals)}",
                flush=True,
            )
            assert (cnt_vals == 0).sum() == 0, f"Есть записи без клипов в {st_name}!"

            adj_bank = None
            mat_clip = psd_clip = rec_mat_base = rec_psd_base = None
            if args.model == "stgcn":
                if any(a in ("dynamic", "shuffled_time") for a in adj_modes):
                    adj_bank = build_snapshot_adj_bank(dw_sub, n_roi, triu_i, triu_j, density=args.density)
                    print(f"  Граф-банк {st_name} готов за {time.perf_counter()-t0:.1f}с", flush=True)
            else:
                mat_clip = triu_to_sym(dw_sub[clip_snaps].mean(axis=1), n_roi, triu_i, triu_j)
                psd_clip = x_psd[clip_snaps].mean(axis=1)
                rec_mat_base = triu_to_sym(rec_dwpli_all[:, :, st_code].mean(axis=1), n_roi, triu_i, triu_j)
                rec_psd_base = rec_psd_all[:, :, st_code].mean(axis=1)
                print(f"  Клип-матрицы {st_name} готовы за {time.perf_counter()-t0:.1f}с", flush=True)

            state_cache[st_name] = {
                "x_psd": x_psd, "x_str": x_str, "snap_subj": s_sub,
                "clip_snaps": clip_snaps, "clip_subj": clip_subj, "clip_cond": clip_cond,
                "adj_bank": adj_bank, "mat_clip": mat_clip, "psd_clip": psd_clip,
                "rec_mat_base": rec_mat_base, "rec_psd_base": rec_psd_base,
                "rec_psd_mean": rec_psd_all[:, :, st_code],
                "rec_dwpli_mean": rec_dwpli_all[:, :, st_code],
                "rec_str_mean": rec_str_all[:, :, st_code],
            }

        if args.model == "stgcn":
            for task in tasks:
                for norm_mode in norms:
                    for adj_mode in adj_modes:
                        for st_name in states:
                            s, o, p = train_and_eval_stgcn(
                                state_data=state_cache[st_name], subjects=subjects, conditions=conditions,
                                roi_names=roi_names, triu_i=triu_i, triu_j=triu_j, state_name=st_name,
                                task=task, norm_mode=norm_mode, adj_mode=adj_mode, band_set=args.bands,
                                use_strength=args.use_strength, readout=args.readout,
                                gated=args.gated, init_gate=args.init_gate, noise_std=args.noise_std,
                                c_hid=args.c_hid, k_t=args.k_t, dropout=args.dropout, epochs=args.epochs,
                                batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                                per_pair=args.per_pair, density=args.density, seeds=seeds, device=device,
                            )
                            summaries.append(s)
                            oof_dfs.append(o)
                            ens_probs_map[(task, norm_mode, adj_mode, st_name)] = p
                        _append_late_fusion(
                            summaries, ens_probs_map,
                            (task, norm_mode, adj_mode, "EC"), (task, norm_mode, adj_mode, "EO"),
                            subjects,
                            {"model": "stgcn_gated" if args.gated else "stgcn", "level": "clip",
                             "task": task, "norm": norm_mode, "adj_mode": adj_mode, "bands": args.bands,
                             "use_strength": args.use_strength, "use_psd": True, "readout": args.readout,
                             "c_hid": args.c_hid, "n_params": summaries[-1]["n_params"]},
                        )
        else:
            for task in tasks:
                for norm_mode in norms:
                    for use_psd in psd_modes:
                        for st_name in states:
                            s, o, p = train_and_eval_edge_clip(
                                model_name=args.model, state_data=state_cache[st_name],
                                subjects=subjects, conditions=conditions, triu_i=triu_i, triu_j=triu_j,
                                state_name=st_name, task=task, norm_mode=norm_mode, band_set=args.bands,
                                use_psd=use_psd, dropout=args.dropout, epochs=args.epochs,
                                batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                                per_pair=args.per_pair, noise_std=args.noise_std, seeds=seeds, device=device,
                            )
                            summaries.append(s)
                            oof_dfs.append(o)
                            ens_probs_map[(task, norm_mode, use_psd, st_name)] = p
                        _append_late_fusion(
                            summaries, ens_probs_map,
                            (task, norm_mode, use_psd, "EC"), (task, norm_mode, use_psd, "EO"),
                            subjects,
                            {"model": args.model, "level": "clip", "task": task, "norm": norm_mode, "adj_mode": "edges",
                             "bands": args.bands, "use_strength": False, "use_psd": use_psd, "readout": "edge_pool",
                             "c_hid": 4, "n_params": summaries[-1]["n_params"]},
                        )

    sum_path = args.out_dir / f"stgcn_summary_{args.tag}.csv"
    oof_path = args.out_dir / f"stgcn_oof_{args.tag}.csv"
    pd.DataFrame(summaries).to_csv(sum_path, index=False)
    pd.concat(oof_dfs, ignore_index=True).to_csv(oof_path, index=False)
    print(f"\nСохранено: {sum_path} и {oof_path}", flush=True)


if __name__ == "__main__":
    main()
