from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.stgcn import MiniBrainNetCNN
from src.neuro_atlas import (
    LOBE_NAMES_RU,
    LOBE_ORDER,
    LOBE_SHORT_RU,
    NL_LABELS_RU,
    build_roi_masks,
    compute_single_indices,
    compute_transition_indices,
    pct_band_label,
    percentile_rank,
    z_grade,
)

BAND_RU = {
    "delta": "дельта",
    "theta": "тета",
    "alpha": "альфа",
    "beta1": "бета-1",
    "beta2": "бета-2",
    "beta3": "бета-3",
    "beta4": "бета-4",
}

SINGLE_INDEX_META = [
    ("global_dwpli", "Глобальная связность (dwPLI)", "{:.4f}"),
    ("inter_intra_ratio", "Межполушарный баланс (inter/intra)", "{:.3f}"),
    ("hemi_asym_dwpli", "Полушарная асимметрия связности (+прав/-лев)", "{:+.3f}"),
    ("frontal_alpha_asymmetry", "Лобная альфа-асимметрия (FAA, +прав/-лев)", "{:+.3f}"),
    ("occipital_alpha_dwpli", "Затылочная альфа-связность (dwPLI)", "{:.4f}"),
    ("occipital_alpha_psd", "Затылочная альфа-мощность (log-PSD)", "{:.3f}"),
]

TRANS_INDEX_META = [
    ("graph_reconfig_cos", "Глобальная перестройка графа (cos-dist)", "{:.3f}"),
    ("delta_global_dwpli", "Сдвиг глобальной связности (d dwPLI)", "{:+.4f}"),
    ("delta_occipital_alpha_dwpli", "Затылочная альфа-связность (d dwPLI)", "{:+.4f}"),
    ("delta_occipital_alpha_psd", "Затылочная альфа-мощность (d log-PSD)", "{:+.3f}"),
    ("delta_inter_intra_ratio", "Сдвиг межполушарного баланса", "{:+.3f}"),
    ("delta_hemi_asym_dwpli", "Сдвиг полушарной асимметрии (+вправо/-влево)", "{:+.3f}"),
    ("delta_frontal_alpha_asymmetry", "Сдвиг лобной альфа-асимметрии (dFAA)", "{:+.3f}"),
]


def _norm_summary(val: float, ref_arr: np.ndarray | None) -> dict[str, Any]:
    if ref_arr is None or ref_arr.size == 0:
        return {
            "value": round(float(val), 5),
            "percentile": None,
            "median": None,
            "iqr": None,
            "z_group": None,
            "grade": None,
            "band_label": None,
        }
    arr = np.asarray(ref_arr, dtype=np.float64)
    pct = percentile_rank(val, arr)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    sd = max(float(arr.std()), 1e-6)
    z = float((val - arr.mean()) / sd)
    return {
        "value": round(float(val), 5),
        "percentile": round(pct, 1),
        "median": round(float(med), 5),
        "iqr": [round(float(q25), 5), round(float(q75), 5)],
        "z_group": round(z, 2),
        "grade": z_grade(z),
        "band_label": pct_band_label(pct),
    }


def _fmt_pct(pct: float | None) -> str:
    return f"P{pct:.0f}" if pct is not None else "-"


def _cosine_matrix(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    xn = np.divide(arr, np.where(norms > 1e-12, norms, 1.0))
    mat = np.clip(xn @ xn.T, -1.0, 1.0)
    np.fill_diagonal(mat, 1.0)
    return mat


def _pearson_matrix(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    xc = arr - arr.mean(axis=1, keepdims=True)
    return _cosine_matrix(xc)


def _dist_stats(arr: np.ndarray) -> dict[str, Any]:
    vals = np.asarray(arr, dtype=np.float64)
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    return {
        "median": round(float(med), 4),
        "iqr": [round(float(q25), 4), round(float(q75), 4)],
        "mean": round(float(vals.mean()), 4),
        "sd": round(float(vals.std()), 4),
        "min": round(float(vals.min()), 4),
        "max": round(float(vals.max()), 4),
    }


def _save_square_matrix_csv(path: Path, subjects: list[str], matrix: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", *subjects])
        for s, row in zip(subjects, matrix):
            w.writerow([s, *[f"{v:.4f}" for v in row]])


class EEGStateAnalyzer:
    """Инференс MiniBrainNetCNN + нормативная нейрофизиология + межсубъектное и когортное сравнение."""

    def __init__(self, artifact_path: str | Path, device: str = "cpu") -> None:
        self.artifact_path = Path(artifact_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.artifact_path, map_location="cpu", weights_only=True)

        self.version = int(ckpt.get("version", 1))
        self.cfg = ckpt["model_config"]
        self.state = str(ckpt["state"])
        self.band_set = str(ckpt["band_set"])
        self.band_names: list[str] = list(ckpt["band_names"])
        self.use_psd_feat: bool = bool(ckpt.get("use_psd_feat", True))
        self.nl_features: list[str] = [str(x) for x in ckpt.get("nl_features", [])]
        self.conditions: list[str] = list(ckpt["conditions"])
        self.roi_names: list[str] = list(ckpt["roi_names"])
        self.train_subjects: list[str] = list(ckpt["train_subjects"])
        self.holdout_subject: str = str(ckpt.get("holdout_subject", ""))
        self.meta: dict[str, Any] = dict(ckpt.get("meta", {}))

        self.triu_i = ckpt["triu_i"].numpy().astype(np.int64)
        self.triu_j = ckpt["triu_j"].numpy().astype(np.int64)
        self.n_bands = int(self.cfg["n_bands"])
        self.n_classes = int(self.cfg["n_classes"])
        self.n_roi = int(self.cfg["n_roi"])
        self.n_edges = len(self.triu_i)

        self.masks = build_roi_masks(self.roi_names, self.triu_i, self.triu_j)
        self.roi_meta = self.masks["parsed"]

        ns = ckpt["norm_stats"]
        self.mat_mu = ns["mat_mu"].numpy().astype(np.float32)
        self.mat_sd = ns["mat_sd"].numpy().astype(np.float32)
        self.psd_mu = ns["psd_mu"].numpy().astype(np.float32)
        self.psd_sd = ns["psd_sd"].numpy().astype(np.float32)
        self.node_mu = ns["node_mu"].numpy().astype(np.float32) if "node_mu" in ns else self.psd_mu
        self.node_sd = ns["node_sd"].numpy().astype(np.float32) if "node_sd" in ns else self.psd_sd

        rs = ckpt["ref_stats"]
        self.ref_edge_mean = rs["edge_mean"].numpy().astype(np.float32)
        self.ref_edge_sd = rs["edge_sd"].numpy().astype(np.float32)
        self.ref_psd_mean = rs["psd_mean"].numpy().astype(np.float32)
        self.ref_psd_sd = rs["psd_sd"].numpy().astype(np.float32)
        self.ref_delta_edge_sd = rs["delta_edge_sd"].numpy().astype(np.float32)
        self.ref_delta_psd_sd = rs["delta_psd_sd"].numpy().astype(np.float32)
        self.ref_nl_mean = rs["nl_mean"].numpy().astype(np.float32) if "nl_mean" in rs else None
        self.ref_nl_sd = rs["nl_sd"].numpy().astype(np.float32) if "nl_sd" in rs else None
        self.ref_delta_nl_sd = rs["delta_nl_sd"].numpy().astype(np.float32) if "delta_nl_sd" in rs else None

        self.normative: dict[str, Any] = {}
        if "normative" in ckpt:
            norm = ckpt["normative"]
            self.normative = {
                "lobe_order": list(norm["lobe_order"]),
                "single_scalars": {c: {k: v.numpy() for k, v in d.items()} for c, d in norm["single_scalars"].items()},
                "single_lobe_str": {c: v.numpy() for c, v in norm["single_lobe_str"].items()},
                "single_lobe_psd": {c: v.numpy() for c, v in norm["single_lobe_psd"].items()},
                "trans_scalars": {t: {k: v.numpy() for k, v in d.items()} for t, d in norm["trans_scalars"].items()},
                "trans_lobe_str": {t: v.numpy() for t, v in norm["trans_lobe_str"].items()},
                "trans_lobe_psd": {t: v.numpy() for t, v in norm["trans_lobe_psd"].items()},
            }

        self.models: list[MiniBrainNetCNN] = []
        for sd in ckpt["state_dicts"]:
            m = MiniBrainNetCNN(**self.cfg).to(self.device)
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    def _to_edges_and_mat(self, dwpli: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(dwpli, dtype=np.float32)
        if arr.shape == (self.n_bands, self.n_edges):
            mat = np.zeros((self.n_bands, self.n_roi, self.n_roi), dtype=np.float32)
            mat[:, self.triu_i, self.triu_j] = arr
            mat[:, self.triu_j, self.triu_i] = arr
            return arr, mat
        if arr.shape == (self.n_bands, self.n_roi, self.n_roi):
            mat = 0.5 * (arr + np.swapaxes(arr, -1, -2))
            diag = np.arange(self.n_roi)
            mat[:, diag, diag] = 0.0
            edges = mat[:, self.triu_i, self.triu_j]
            return edges.astype(np.float32), mat.astype(np.float32)
        raise ValueError(
            f"Неверная форма dwpli: {arr.shape}. Ожидается ({self.n_bands}, {self.n_edges}) или ({self.n_bands}, {self.n_roi}, {self.n_roi})."
        )

    def _check_psd(self, log_psd: np.ndarray) -> np.ndarray:
        arr = np.asarray(log_psd, dtype=np.float32)
        if arr.shape != (self.n_bands, self.n_roi):
            raise ValueError(f"Неверная форма log_psd: {arr.shape}. Ожидается ({self.n_bands}, {self.n_roi}).")
        return arr

    def _check_nl(self, nl: np.ndarray | None) -> np.ndarray | None:
        if not self.nl_features:
            return None
        if nl is None:
            raise ValueError(
                f"Модель обучена с нелинейными признаками {self.nl_features}, но они не переданы."
            )
        arr = np.asarray(nl, dtype=np.float32)
        expected = (len(self.nl_features), self.n_roi)
        if arr.shape != expected:
            raise ValueError(f"Неверная форма nl: {arr.shape}. Ожидается {expected}.")
        return arr

    def _build_node_tensor(self, psd: np.ndarray, nl: np.ndarray | None) -> np.ndarray | None:
        if int(self.cfg.get("use_psd", 1)) == 0:
            return None
        parts: list[np.ndarray] = []
        if self.use_psd_feat:
            parts.append(psd)
        if nl is not None:
            parts.append(nl)
        if not parts:
            return None
        return np.concatenate(parts, axis=0).astype(np.float32)

    def _predict_probs(
        self,
        mat: np.ndarray,
        psd: np.ndarray,
        nl: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        m_n = (mat - self.mat_mu[:, None, None]) / self.mat_sd[:, None, None]
        diag = np.arange(self.n_roi)
        m_n[:, diag, diag] = 0.0
        m_t = torch.from_numpy(m_n[None, ...]).to(self.device)

        node_arr = self._build_node_tensor(psd, nl)
        if node_arr is not None:
            p_n = (node_arr - self.node_mu) / self.node_sd
            p_t = torch.from_numpy(p_n[None, ...]).to(self.device)
        else:
            p_t = None

        seed_probs = np.zeros((len(self.models), self.n_classes), dtype=np.float64)
        with torch.no_grad():
            for i, model in enumerate(self.models):
                seed_probs[i] = torch.softmax(model(m_t, p_t), dim=1).cpu().numpy()[0]
        return seed_probs.mean(axis=0), seed_probs.std(axis=0)

    def _get_trans_norm_key(self, trans_key: str | None) -> str | None:
        if not self.normative:
            return None
        ts = self.normative["trans_scalars"]
        if trans_key and trans_key in ts:
            return trans_key
        return "__pooled__" if "__pooled__" in ts else None

    @staticmethod
    def _classify_profile(
        reconf_pct: float | None,
        occ_alpha_dwpli: float,
        occ_alpha_psd: float,
    ) -> str:
        pct = 50.0 if reconf_pct is None else float(reconf_pct)
        if pct < 25.0:
            return "слабая перестройка"
        if occ_alpha_dwpli < 0 and occ_alpha_psd < 0:
            return "альфа-десинхронизация (зрит.)"
        if occ_alpha_dwpli > 0:
            return "альфа-синхронизация"
        return "смешанная перестройка"

    def analyze_recording(
        self,
        dwpli: np.ndarray,
        log_psd: np.ndarray,
        label: str = "recording",
        ref_cond: str = "fon",
        top_k: int = 8,
        nl: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Анализ одной записи: вероятности, графовые и нелинейные индексы с перцентилями, доли×ритмы и резюме."""
        edges, mat = self._to_edges_and_mat(dwpli)
        psd = self._check_psd(log_psd)
        nl_arr = self._check_nl(nl)
        probs, probs_std = self._predict_probs(mat, psd, nl_arr)

        pred_idx = int(np.argmax(probs))
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / np.log(self.n_classes))
        fon_idx = self.conditions.index("fon")
        ref_idx = self.conditions.index(ref_cond) if ref_cond in self.conditions else fon_idx
        ref_name = self.conditions[ref_idx]

        z_edges_ref = (edges - self.ref_edge_mean[ref_idx]) / self.ref_edge_sd[ref_idx]
        z_psd_ref = (psd - self.ref_psd_mean[ref_idx]) / self.ref_psd_sd[ref_idx]

        s_idx = compute_single_indices(
            edges, mat, psd, self.band_names, self.masks,
            nl=nl_arr, nl_names=self.nl_features if nl_arr is not None else None,
        )
        norm_sc = self.normative.get("single_scalars", {}).get(ref_name, {}) if self.normative else {}
        norm_ls = self.normative.get("single_lobe_str", {}).get(ref_name) if self.normative else None
        norm_lp = self.normative.get("single_lobe_psd", {}).get(ref_name) if self.normative else None

        indices_norm = {k: _norm_summary(v, norm_sc.get(k)) for k, v in s_idx["scalars"].items()}

        lobe_profile: dict[str, dict[str, Any]] = {}
        for li, lb in enumerate(LOBE_ORDER):
            lobe_profile[lb] = {"lobe_ru": LOBE_NAMES_RU[lb], "bands": {}}
            for bi, bn in enumerate(self.band_names):
                sv = s_idx["lobe_strength"][lb][bn]
                pv = s_idx["lobe_psd"][lb][bn]
                s_ref = norm_ls[:, li, bi] if norm_ls is not None else None
                p_ref = norm_lp[:, li, bi] if norm_lp is not None else None
                lobe_profile[lb]["bands"][bn] = {
                    "strength": _norm_summary(sv, s_ref),
                    "log_psd": _norm_summary(pv, p_ref),
                }

        band_summary = {}
        for b, b_name in enumerate(self.band_names):
            band_summary[b_name] = {
                "mean_dwpli": round(float(edges[b].mean()), 5),
                "ref_dwpli": round(float(self.ref_edge_mean[ref_idx, b].mean()), 5),
                "mean_z_dwpli": round(float(z_edges_ref[b].mean()), 3),
                "dwpli_pct": indices_norm.get(f"band_{b_name}_dwpli", {}).get("percentile"),
                "mean_log_psd": round(float(psd[b].mean()), 4),
                "mean_z_psd": round(float(z_psd_ref[b].mean()), 3),
                "psd_pct": indices_norm.get(f"band_{b_name}_psd", {}).get("percentile"),
            }

        flat_z_e = z_edges_ref.reshape(-1)
        top_edges = []
        for idx in np.argsort(np.abs(flat_z_e))[::-1][:top_k]:
            b, e = divmod(int(idx), self.n_edges)
            ri, rj = int(self.triu_i[e]), int(self.triu_j[e])
            zv = float(z_edges_ref[b, e])
            top_edges.append({
                "band": self.band_names[b],
                "roi_a": self.roi_names[ri],
                "roi_b": self.roi_names[rj],
                "roi_a_ru": self.roi_meta[ri]["name_ru"],
                "roi_b_ru": self.roi_meta[rj]["name_ru"],
                "dwpli": round(float(edges[b, e]), 4),
                "ref_mean": round(float(self.ref_edge_mean[ref_idx, b, e]), 4),
                "z_vs_ref": round(zv, 2),
                "grade": z_grade(zv),
            })

        flat_z_p = z_psd_ref.reshape(-1)
        top_rois_psd = []
        for idx in np.argsort(np.abs(flat_z_p))[::-1][:top_k]:
            b, r = divmod(int(idx), self.n_roi)
            zv = float(z_psd_ref[b, r])
            top_rois_psd.append({
                "band": self.band_names[b],
                "roi": self.roi_names[r],
                "roi_ru": self.roi_meta[r]["name_ru"],
                "lobe_ru": self.roi_meta[r]["lobe_ru"],
                "log_psd": round(float(psd[b, r]), 4),
                "ref_mean": round(float(self.ref_psd_mean[ref_idx, b, r]), 4),
                "z_vs_ref": round(zv, 2),
                "grade": z_grade(zv),
            })

        res: dict[str, Any] = {
            "mode": "single",
            "label": label,
            "ref_cond": ref_name,
            "state": self.state,
            "band_set": self.band_set,
            "use_psd_feat": self.use_psd_feat,
            "nl_features": list(self.nl_features),
            "predicted_state": self.conditions[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "entropy_norm": round(ent, 4),
            "probs": {c: round(float(probs[i]), 4) for i, c in enumerate(self.conditions)},
            "probs_std": {c: round(float(probs_std[i]), 4) for i, c in enumerate(self.conditions)},
            "active_vs_fon": {
                "p_fon": round(float(probs[fon_idx]), 4),
                "p_active": round(float(1.0 - probs[fon_idx]), 4),
            },
            "indices": indices_norm,
            "lobe_profile": lobe_profile,
            "band_summary": band_summary,
            "top_edges_vs_ref": top_edges,
            "top_rois_psd_vs_ref": top_rois_psd,
        }
        res["narrative"] = generate_narrative(res)
        return res

    def compare_recordings(
        self,
        dwpli_a: np.ndarray,
        log_psd_a: np.ndarray,
        dwpli_b: np.ndarray,
        log_psd_b: np.ndarray,
        name_a: str = "A",
        name_b: str = "B",
        transition_key: str | None = None,
        top_k: int = 8,
        nl_a: np.ndarray | None = None,
        nl_b: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Сравнение двух состояний (B минус A) с нормативными перцентилями, долями мозга и резюме."""
        edges_a, mat_a = self._to_edges_and_mat(dwpli_a)
        edges_b, mat_b = self._to_edges_and_mat(dwpli_b)
        psd_a = self._check_psd(log_psd_a)
        psd_b = self._check_psd(log_psd_b)
        nl_arr_a = self._check_nl(nl_a)
        nl_arr_b = self._check_nl(nl_b)

        res_a = self.analyze_recording(edges_a, psd_a, label=name_a, top_k=top_k, nl=nl_arr_a)
        res_b = self.analyze_recording(edges_b, psd_b, label=name_b, top_k=top_k, nl=nl_arr_b)
        t_idx = compute_transition_indices(
            edges_a, mat_a, psd_a, edges_b, mat_b, psd_b, self.band_names, self.masks,
            nl_a=nl_arr_a, nl_b=nl_arr_b,
            nl_names=self.nl_features if (nl_arr_a is not None and nl_arr_b is not None) else None,
        )

        tkey = self._get_trans_norm_key(transition_key)
        norm_sc = self.normative["trans_scalars"][tkey] if tkey else {}
        norm_ls = self.normative["trans_lobe_str"][tkey] if tkey else None
        norm_lp = self.normative["trans_lobe_psd"][tkey] if tkey else None

        trans_indices = {k: _norm_summary(v, norm_sc.get(k)) for k, v in t_idx["scalars"].items()}

        lobe_shifts: dict[str, dict[str, Any]] = {}
        for li, lb in enumerate(LOBE_ORDER):
            lobe_shifts[lb] = {"lobe_ru": LOBE_NAMES_RU[lb], "bands": {}}
            for bi, bn in enumerate(self.band_names):
                ds = t_idx["lobe_strength_delta"][lb][bn]
                dp = t_idx["lobe_psd_delta"][lb][bn]
                s_ref = norm_ls[:, li, bi] if norm_ls is not None else None
                p_ref = norm_lp[:, li, bi] if norm_lp is not None else None
                lobe_shifts[lb]["bands"][bn] = {
                    "delta_strength": _norm_summary(ds, s_ref),
                    "delta_log_psd": _norm_summary(dp, p_ref),
                }

        delta_probs = {c: round(float(res_b["probs"][c] - res_a["probs"][c]), 4) for c in self.conditions}
        delta_active = round(float(res_b["active_vs_fon"]["p_active"] - res_a["active_vs_fon"]["p_active"]), 4)

        d_edges = edges_b - edges_a
        d_edges_z = d_edges / self.ref_delta_edge_sd
        d_psd = psd_b - psd_a
        d_psd_z = d_psd / self.ref_delta_psd_sd
        str_a = t_idx["idx_a"]["strength_matrix"]
        str_b = t_idx["idx_b"]["strength_matrix"]
        d_str = str_b - str_a

        band_shifts = {}
        for b, b_name in enumerate(self.band_names):
            ma, mb = float(edges_a[b].mean()), float(edges_b[b].mean())
            band_shifts[b_name] = {
                "dwpli_a": round(ma, 5),
                "dwpli_b": round(mb, 5),
                "delta_dwpli": round(mb - ma, 5),
                "rel_change_pct": round(100.0 * (mb - ma) / max(abs(ma), 1e-6), 2),
                "reconfig_cos": round(float(t_idx["per_band_reconfig"][b_name]), 4),
                "delta_dwpli_pct": trans_indices.get(f"delta_band_{b_name}_dwpli", {}).get("percentile"),
                "delta_log_psd": round(float(d_psd[b].mean()), 4),
            }

        def _extract_edges(order_idx: np.ndarray) -> list[dict[str, Any]]:
            out = []
            for idx in order_idx:
                b, e = divmod(int(idx), self.n_edges)
                ri, rj = int(self.triu_i[e]), int(self.triu_j[e])
                zv = float(d_edges_z[b, e])
                out.append({
                    "band": self.band_names[b],
                    "roi_a": self.roi_names[ri],
                    "roi_b": self.roi_names[rj],
                    "roi_a_ru": self.roi_meta[ri]["name_ru"],
                    "roi_b_ru": self.roi_meta[rj]["name_ru"],
                    "lobe_a": self.roi_meta[ri]["lobe"],
                    "lobe_b": self.roi_meta[rj]["lobe"],
                    "val_a": round(float(edges_a[b, e]), 4),
                    "val_b": round(float(edges_b[b, e]), 4),
                    "delta": round(float(d_edges[b, e]), 4),
                    "delta_z": round(zv, 2),
                    "grade": z_grade(zv),
                })
            return out

        flat_de = d_edges.reshape(-1)
        top_inc = _extract_edges(np.argsort(flat_de)[::-1][:top_k])
        top_dec = _extract_edges(np.argsort(flat_de)[:top_k])

        flat_ds = d_str.reshape(-1)
        top_roi_strength_shifts = []
        for idx in np.argsort(np.abs(flat_ds))[::-1][:top_k]:
            b, r = divmod(int(idx), self.n_roi)
            top_roi_strength_shifts.append({
                "band": self.band_names[b],
                "roi": self.roi_names[r],
                "roi_ru": self.roi_meta[r]["name_ru"],
                "lobe_ru": self.roi_meta[r]["lobe_ru"],
                "strength_a": round(float(str_a[b, r]), 4),
                "strength_b": round(float(str_b[b, r]), 4),
                "delta": round(float(d_str[b, r]), 4),
            })

        flat_dp = d_psd_z.reshape(-1)
        top_roi_psd_shifts = []
        for idx in np.argsort(np.abs(flat_dp))[::-1][:top_k]:
            b, r = divmod(int(idx), self.n_roi)
            zv = float(d_psd_z[b, r])
            top_roi_psd_shifts.append({
                "band": self.band_names[b],
                "roi": self.roi_names[r],
                "roi_ru": self.roi_meta[r]["name_ru"],
                "lobe_ru": self.roi_meta[r]["lobe_ru"],
                "log_psd_a": round(float(psd_a[b, r]), 4),
                "log_psd_b": round(float(psd_b[b, r]), 4),
                "delta": round(float(d_psd[b, r]), 4),
                "delta_z": round(zv, 2),
                "grade": z_grade(zv),
            })

        res: dict[str, Any] = {
            "mode": "compare",
            "name_a": name_a,
            "name_b": name_b,
            "transition_norm_ref": tkey,
            "state": self.state,
            "band_set": self.band_set,
            "nl_features": list(self.nl_features),
            "recording_a": res_a,
            "recording_b": res_b,
            "delta_probs": delta_probs,
            "delta_active_prob": delta_active,
            "transition_indices": trans_indices,
            "lobe_shifts": lobe_shifts,
            "band_shifts": band_shifts,
            "top_edge_increases": top_inc,
            "top_edge_decreases": top_dec,
            "top_roi_strength_shifts": top_roi_strength_shifts,
            "top_roi_psd_shifts": top_roi_psd_shifts,
        }
        res["narrative"] = generate_narrative(res)
        return res

    def compare_subjects(
        self,
        npz_path: str | Path,
        subj_a: str,
        subj_b: str,
        transition: tuple[str, str] | None = ("fon", "own"),
        cond: str | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Сравнение двух испытуемых: по вектору реакции (B-A, рекомендуется) или напрямую в одном состоянии."""
        if cond is not None:
            dw_a, ps_a, nl_a = self.load_features_from_npz(npz_path, subj_a, cond)
            dw_b, ps_b, nl_b = self.load_features_from_npz(npz_path, subj_b, cond)
            ea, _ = self._to_edges_and_mat(dw_a)
            eb, _ = self._to_edges_and_mat(dw_b)
            ra = self.analyze_recording(ea, ps_a, label=f"{subj_a}:{cond}", ref_cond=cond, top_k=top_k, nl=nl_a)
            rb = self.analyze_recording(eb, ps_b, label=f"{subj_b}:{cond}", ref_cond=cond, top_k=top_k, nl=nl_b)

            va, vb = ea.reshape(-1).astype(np.float64), eb.reshape(-1).astype(np.float64)
            cos_sim = float(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-12))
            corr = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 0 and vb.std() > 0 else 0.0

            idx_comp = {}
            for k, _, _ in SINGLE_INDEX_META:
                xa, xb = ra["indices"][k], rb["indices"][k]
                idx_comp[k] = {
                    "subj_a": xa["value"],
                    "pct_a": xa["percentile"],
                    "subj_b": xb["value"],
                    "pct_b": xb["percentile"],
                    "diff_b_minus_a": round(xb["value"] - xa["value"], 5),
                }

            res: dict[str, Any] = {
                "mode": "compare_subjects_state",
                "subj_a": subj_a,
                "subj_b": subj_b,
                "cond": cond,
                "state": self.state,
                "band_set": self.band_set,
                "similarity": {"cosine": round(cos_sim, 4), "pearson_r": round(corr, 4)},
                "index_comparison": idx_comp,
                "res_a": ra,
                "res_b": rb,
                "in_train": {subj_a: subj_a in self.train_subjects, subj_b: subj_b in self.train_subjects},
            }
            res["narrative"] = generate_narrative(res)
            return res

        assert transition is not None
        c1, c2 = transition
        tkey = f"{c1}->{c2}"
        dw_a1, ps_a1, nl_a1 = self.load_features_from_npz(npz_path, subj_a, c1)
        dw_a2, ps_a2, nl_a2 = self.load_features_from_npz(npz_path, subj_a, c2)
        dw_b1, ps_b1, nl_b1 = self.load_features_from_npz(npz_path, subj_b, c1)
        dw_b2, ps_b2, nl_b2 = self.load_features_from_npz(npz_path, subj_b, c2)

        cmp_a = self.compare_recordings(
            dw_a1, ps_a1, dw_a2, ps_a2,
            name_a=f"{subj_a}:{c1}", name_b=f"{subj_a}:{c2}", transition_key=tkey, top_k=top_k,
            nl_a=nl_a1, nl_b=nl_a2,
        )
        cmp_b = self.compare_recordings(
            dw_b1, ps_b1, dw_b2, ps_b2,
            name_a=f"{subj_b}:{c1}", name_b=f"{subj_b}:{c2}", transition_key=tkey, top_k=top_k,
            nl_a=nl_b1, nl_b=nl_b2,
        )

        da_e = dw_a2 - dw_a1
        db_e = dw_b2 - dw_b1
        va, vb = da_e.reshape(-1).astype(np.float64), db_e.reshape(-1).astype(np.float64)
        cos_sim = float(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-12))
        corr = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 0 and vb.std() > 0 else 0.0

        band_corr = {}
        for b, bn in enumerate(self.band_names):
            xa, xb = da_e[b].astype(np.float64), db_e[b].astype(np.float64)
            r = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() > 0 and xb.std() > 0 else 0.0
            band_corr[bn] = round(r, 3)

        idx_comp = {}
        for k, _, _ in TRANS_INDEX_META:
            xa, xb = cmp_a["transition_indices"][k], cmp_b["transition_indices"][k]
            idx_comp[k] = {
                "subj_a": xa["value"],
                "pct_a": xa["percentile"],
                "subj_b": xb["value"],
                "pct_b": xb["percentile"],
                "diff_b_minus_a": round(xb["value"] - xa["value"], 5),
            }

        lobe_comp: dict[str, dict[str, Any]] = {}
        for lb in LOBE_ORDER:
            lobe_comp[lb] = {"lobe_ru": LOBE_NAMES_RU[lb], "bands": {}}
            for bn in self.band_names:
                sa = cmp_a["lobe_shifts"][lb]["bands"][bn]["delta_strength"]["value"]
                sb = cmp_b["lobe_shifts"][lb]["bands"][bn]["delta_strength"]["value"]
                lobe_comp[lb]["bands"][bn] = {
                    "subj_a": sa,
                    "subj_b": sb,
                    "diff_b_minus_a": round(sb - sa, 5),
                }

        diff_edges = db_e - da_e
        flat_diff = np.abs(diff_edges).reshape(-1)
        top_div_edges = []
        for idx in np.argsort(flat_diff)[::-1][:top_k]:
            b, e = divmod(int(idx), self.n_edges)
            ri, rj = int(self.triu_i[e]), int(self.triu_j[e])
            top_div_edges.append({
                "band": self.band_names[b],
                "roi_a": self.roi_names[ri],
                "roi_b": self.roi_names[rj],
                "roi_a_ru": self.roi_meta[ri]["name_ru"],
                "roi_b_ru": self.roi_meta[rj]["name_ru"],
                "delta_subj_a": round(float(da_e[b, e]), 4),
                "delta_subj_b": round(float(db_e[b, e]), 4),
                "diff_b_minus_a": round(float(diff_edges[b, e]), 4),
            })

        res = {
            "mode": "compare_subjects_reaction",
            "subj_a": subj_a,
            "subj_b": subj_b,
            "transition": tkey,
            "state": self.state,
            "band_set": self.band_set,
            "reaction_similarity": {
                "cosine": round(cos_sim, 4),
                "pearson_r": round(corr, 4),
                "per_band_r": band_corr,
            },
            "index_comparison": idx_comp,
            "lobe_comparison": lobe_comp,
            "top_divergent_edges": top_div_edges,
            "cmp_a": cmp_a,
            "cmp_b": cmp_b,
            "in_train": {subj_a: subj_a in self.train_subjects, subj_b: subj_b in self.train_subjects},
        }
        res["narrative"] = generate_narrative(res)
        return res

    def compare_all_subjects(
        self,
        npz_path: str | Path,
        transition: tuple[str, str] | None = ("fon", "own"),
        cond: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Попарное сравнение ВСЕХ испытуемых из npz (все N*(N-1)/2 пар): граф, ритмы, макро-профиль и типичность."""
        npz = np.load(npz_path, allow_pickle=False)
        subjects = [str(s) for s in npz["subjects"]]
        conditions = [str(c) for c in npz["conditions"]]
        band_ids = [str(b) for b in npz["band_ids"]]
        n = len(subjects)
        if n < 2:
            raise ValueError(f"Для попарного сравнения нужно минимум 2 испытуемых, найдено: {n}.")

        st_code = 0 if self.state == "EC" else 1
        b_idx = [band_ids.index(b) for b in self.band_names]
        rec_dw = npz["rec_dwpli_mean"]
        rec_ps = npz["rec_psd_mean"]
        use_nl = bool(self.nl_features) and ("rec_nl_mean" in npz) and ("nl_ids" in npz)
        nl_idx = [list(map(str, npz["nl_ids"])).index(k) for k in self.nl_features] if use_nl else []
        rec_nl = npz["rec_nl_mean"] if use_nl else None

        graph_vecs = np.zeros((n, self.n_bands, self.n_edges), dtype=np.float64)
        profiles: list[str] | None = None
        per_subj_scalars: list[dict[str, float]] = []

        if cond is not None:
            if cond not in conditions:
                raise ValueError(f"Условие {cond!r} не найдено в {npz_path}. Доступны: {conditions}")
            ci = conditions.index(cond)
            macro_keys = [k for k, _, _ in SINGLE_INDEX_META] + ([f"nl_{k}" for k in self.nl_features] if use_nl else [])
            macro_raw = np.zeros((n, len(macro_keys)), dtype=np.float64)
            for si in range(n):
                dw = rec_dw[si, ci, st_code, b_idx, :].astype(np.float32)
                ps = rec_ps[si, ci, st_code, b_idx, :].astype(np.float32)
                nl = rec_nl[si, ci, st_code, nl_idx, :].astype(np.float32) if rec_nl is not None else None
                edges, mat = self._to_edges_and_mat(dw)
                psd = self._check_psd(ps)
                graph_vecs[si] = edges
                s_idx = compute_single_indices(
                    edges, mat, psd, self.band_names, self.masks,
                    nl=nl, nl_names=self.nl_features if use_nl else None,
                )
                sc = s_idx["scalars"]
                per_subj_scalars.append(sc)
                macro_raw[si] = [float(sc[k]) for k in macro_keys]
            scope_label = cond
            compare_kind = "state"
        else:
            assert transition is not None
            c1, c2 = transition
            for c in (c1, c2):
                if c not in conditions:
                    raise ValueError(f"Условие {c!r} не найдено в {npz_path}. Доступны: {conditions}")
            ci1, ci2 = conditions.index(c1), conditions.index(c2)
            tkey = f"{c1}->{c2}"
            norm_key = self._get_trans_norm_key(tkey)
            norm_sc = self.normative["trans_scalars"][norm_key] if norm_key else {}
            macro_keys = [k for k, _, _ in TRANS_INDEX_META] + ([f"delta_nl_{k}" for k in self.nl_features] if use_nl else [])
            macro_raw = np.zeros((n, len(macro_keys)), dtype=np.float64)
            profiles = []
            for si in range(n):
                dw1 = rec_dw[si, ci1, st_code, b_idx, :].astype(np.float32)
                ps1 = rec_ps[si, ci1, st_code, b_idx, :].astype(np.float32)
                dw2 = rec_dw[si, ci2, st_code, b_idx, :].astype(np.float32)
                ps2 = rec_ps[si, ci2, st_code, b_idx, :].astype(np.float32)
                nl1 = rec_nl[si, ci1, st_code, nl_idx, :].astype(np.float32) if rec_nl is not None else None
                nl2 = rec_nl[si, ci2, st_code, nl_idx, :].astype(np.float32) if rec_nl is not None else None
                ea, ma = self._to_edges_and_mat(dw1)
                eb, mb = self._to_edges_and_mat(dw2)
                pa = self._check_psd(ps1)
                pb = self._check_psd(ps2)
                graph_vecs[si] = eb - ea
                t_idx = compute_transition_indices(
                    ea, ma, pa, eb, mb, pb, self.band_names, self.masks,
                    nl_a=nl1, nl_b=nl2, nl_names=self.nl_features if use_nl else None,
                )
                sc = t_idx["scalars"]
                per_subj_scalars.append(sc)
                macro_raw[si] = [float(sc[k]) for k in macro_keys]
                reconf_pct = _norm_summary(sc["graph_reconfig_cos"], norm_sc.get("graph_reconfig_cos"))["percentile"]
                profiles.append(
                    self._classify_profile(
                        reconf_pct,
                        float(sc["delta_occipital_alpha_dwpli"]),
                        float(sc["delta_occipital_alpha_psd"]),
                    )
                )
            scope_label = tkey
            compare_kind = "transition"

        flat_graph = graph_vecs.reshape(n, -1)
        r_graph_mat = _pearson_matrix(flat_graph)
        cos_graph_mat = _cosine_matrix(flat_graph)
        r_band_mats = {
            bn: _pearson_matrix(graph_vecs[:, bi, :])
            for bi, bn in enumerate(self.band_names)
        }

        macro_sd = macro_raw.std(axis=0, keepdims=True)
        macro_z = (macro_raw - macro_raw.mean(axis=0, keepdims=True)) / np.where(macro_sd > 1e-12, macro_sd, 1.0)
        cos_macro_mat = _cosine_matrix(macro_z)

        iu, ju = np.triu_indices(n, k=1)
        pairs: list[dict[str, Any]] = []
        for i, j in zip(iu, ju):
            row: dict[str, Any] = {
                "sub_a": subjects[i],
                "sub_b": subjects[j],
                "r_graph": round(float(r_graph_mat[i, j]), 4),
                "cos_graph": round(float(cos_graph_mat[i, j]), 4),
                "cos_macro": round(float(cos_macro_mat[i, j]), 4),
            }
            for bn in self.band_names:
                row[f"r_{bn}"] = round(float(r_band_mats[bn][i, j]), 4)
            if profiles is not None:
                row["profile_a"] = profiles[i]
                row["profile_b"] = profiles[j]
                row["same_profile"] = int(profiles[i] == profiles[j])
                row["abs_diff_reconfig"] = round(
                    abs(float(per_subj_scalars[i]["graph_reconfig_cos"]) - float(per_subj_scalars[j]["graph_reconfig_cos"])),
                    4,
                )
                row["abs_diff_hemi_asym"] = round(
                    abs(float(per_subj_scalars[i]["delta_hemi_asym_dwpli"]) - float(per_subj_scalars[j]["delta_hemi_asym_dwpli"])),
                    4,
                )
            pairs.append(row)

        pairs_by_graph = sorted(pairs, key=lambda x: x["r_graph"], reverse=True)
        pairs_by_macro = sorted(pairs, key=lambda x: x["cos_macro"], reverse=True)

        typicality: list[dict[str, Any]] = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            r_row = r_graph_mat[i, mask]
            m_row = cos_macro_mat[i, mask]
            other_idx = np.where(mask)[0]

            nn_graph_idx = int(other_idx[int(np.argmax(r_row))])
            opp_graph_idx = int(other_idx[int(np.argmin(r_row))])
            nn_macro_idx = int(other_idx[int(np.argmax(m_row))])

            item: dict[str, Any] = {
                "subject": subjects[i],
                "mean_r_graph": round(float(r_row.mean()), 4),
                "median_r_graph": round(float(np.median(r_row)), 4),
                "mean_cos_macro": round(float(m_row.mean()), 4),
                "nearest_graph": subjects[nn_graph_idx],
                "nearest_graph_r": round(float(r_graph_mat[i, nn_graph_idx]), 4),
                "opposite_graph": subjects[opp_graph_idx],
                "opposite_graph_r": round(float(r_graph_mat[i, opp_graph_idx]), 4),
                "nearest_macro": subjects[nn_macro_idx],
                "nearest_macro_cos": round(float(cos_macro_mat[i, nn_macro_idx]), 4),
            }
            if profiles is not None:
                item["profile_type"] = profiles[i]
            typicality.append(item)

        typicality.sort(key=lambda x: x["mean_r_graph"], reverse=True)

        summary: dict[str, Any] = {
            "n_subjects": n,
            "n_pairs": len(pairs),
            "r_graph": _dist_stats(r_graph_mat[iu, ju]),
            "cos_graph": _dist_stats(cos_graph_mat[iu, ju]),
            "cos_macro": _dist_stats(cos_macro_mat[iu, ju]),
            "per_band_r": {bn: _dist_stats(r_band_mats[bn][iu, ju]) for bn in self.band_names},
        }
        if profiles is not None:
            same_mask = np.array([bool(p["same_profile"]) for p in pairs], dtype=bool)
            r_vals = np.array([p["r_graph"] for p in pairs], dtype=np.float64)
            m_vals = np.array([p["cos_macro"] for p in pairs], dtype=np.float64)
            summary["within_vs_between_profile"] = {
                "n_same_profile_pairs": int(same_mask.sum()),
                "n_diff_profile_pairs": int((~same_mask).sum()),
                "same_profile_median_r_graph": round(float(np.median(r_vals[same_mask])), 4) if same_mask.any() else None,
                "diff_profile_median_r_graph": round(float(np.median(r_vals[~same_mask])), 4) if (~same_mask).any() else None,
                "same_profile_median_cos_macro": round(float(np.median(m_vals[same_mask])), 4) if same_mask.any() else None,
                "diff_profile_median_cos_macro": round(float(np.median(m_vals[~same_mask])), 4) if (~same_mask).any() else None,
            }

        res: dict[str, Any] = {
            "mode": "compare_all_subjects",
            "compare_kind": compare_kind,
            "scope": scope_label,
            "state": self.state,
            "band_set": self.band_set,
            "subjects": subjects,
            "band_names": self.band_names,
            "macro_keys": macro_keys,
            "top_k": top_k,
            "summary": summary,
            "top_similar_graph": pairs_by_graph[:top_k],
            "top_opposite_graph": list(reversed(pairs_by_graph[-top_k:])),
            "top_similar_macro": pairs_by_macro[:top_k],
            "top_opposite_macro": list(reversed(pairs_by_macro[-top_k:])),
            "typicality": typicality,
            "pairs": pairs_by_graph,
            "r_graph_matrix": [[round(float(v), 4) for v in row] for row in r_graph_mat],
            "cos_macro_matrix": [[round(float(v), 4) for v in row] for row in cos_macro_mat],
        }
        res["narrative"] = generate_narrative(res)
        return res

    def analyze_cohort(
        self,
        npz_path: str | Path,
        transition: tuple[str, str] = ("fon", "own"),
    ) -> dict[str, Any]:
        """Сводка по всей выборке: несмещённые индексы перестройки, очаги по долям и типология реакций."""
        npz = np.load(npz_path, allow_pickle=False)
        subjects = [str(s) for s in npz["subjects"]]
        c1, c2 = transition
        tkey = f"{c1}->{c2}"

        rows = []
        for subj in subjects:
            dw1, ps1, nl1 = self.load_features_from_npz(npz_path, subj, c1)
            dw2, ps2, nl2 = self.load_features_from_npz(npz_path, subj, c2)
            cmp_res = self.compare_recordings(
                dw1, ps1, dw2, ps2,
                name_a=f"{subj}:{c1}", name_b=f"{subj}:{c2}", transition_key=tkey, top_k=3,
                nl_a=nl1, nl_b=nl2,
            )
            ti = cmp_res["transition_indices"]

            best_lobe, best_band, best_z, best_val = "", "", 0.0, 0.0
            for lb in LOBE_ORDER:
                for bn in self.band_names:
                    st = cmp_res["lobe_shifts"][lb]["bands"][bn]["delta_strength"]
                    zv = st["z_group"] if st["z_group"] is not None else 0.0
                    if abs(zv) > abs(best_z):
                        best_z, best_lobe, best_band, best_val = zv, lb, bn, st["value"]

            occ_d = ti["delta_occipital_alpha_dwpli"]["value"]
            occ_p = ti["delta_occipital_alpha_psd"]["value"]
            profile_type = self._classify_profile(ti["graph_reconfig_cos"]["percentile"], occ_d, occ_p)

            rows.append({
                "subject": subj,
                "in_train": subj in self.train_subjects,
                "graph_reconfig_cos": ti["graph_reconfig_cos"]["value"],
                "reconfig_pct": ti["graph_reconfig_cos"]["percentile"],
                "delta_global_dwpli": ti["delta_global_dwpli"]["value"],
                "delta_occ_alpha_dwpli": occ_d,
                "delta_occ_alpha_psd": occ_p,
                "delta_hemi_asym": ti["delta_hemi_asym_dwpli"]["value"],
                "delta_faa": ti["delta_frontal_alpha_asymmetry"]["value"],
                "dominant_lobe": LOBE_SHORT_RU.get(best_lobe, best_lobe),
                "dominant_band": best_band,
                "dominant_z": round(best_z, 2),
                "dominant_sign": "+" if best_val >= 0 else "-",
                "profile_type": profile_type,
                "dp_active": cmp_res["delta_active_prob"],
                "dp_target": cmp_res["delta_probs"].get(c2, 0.0),
            })

        def _col_stats(key: str) -> dict[str, Any]:
            arr = np.array([r[key] for r in rows], dtype=np.float64)
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            return {
                "mean": round(float(arr.mean()), 5),
                "sd": round(float(arr.std()), 5),
                "median": round(float(med), 5),
                "iqr": [round(float(q25), 5), round(float(q75), 5)],
                "pct_positive": round(float(100.0 * (arr > 0).mean()), 1),
            }

        summary = {
            "n_subjects": len(rows),
            "graph_reconfig_cos": _col_stats("graph_reconfig_cos"),
            "delta_global_dwpli": _col_stats("delta_global_dwpli"),
            "delta_occ_alpha_dwpli": _col_stats("delta_occ_alpha_dwpli"),
            "delta_occ_alpha_psd": _col_stats("delta_occ_alpha_psd"),
            "delta_hemi_asym": _col_stats("delta_hemi_asym"),
            "delta_faa": _col_stats("delta_faa"),
            "profile_counts": {
                pt: sum(1 for r in rows if r["profile_type"] == pt)
                for pt in sorted({r["profile_type"] for r in rows})
            },
        }
        res = {
            "mode": "cohort",
            "transition": tkey,
            "state": self.state,
            "band_set": self.band_set,
            "any_in_train": any(r["in_train"] for r in rows),
            "summary": summary,
            "rows": rows,
        }
        res["narrative"] = generate_narrative(res)
        return res

    def load_features_from_npz(
        self,
        npz_path: str | Path,
        subject: str,
        cond: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        npz = np.load(npz_path, allow_pickle=False)
        subjects = [str(s) for s in npz["subjects"]]
        conditions = [str(c) for c in npz["conditions"]]
        band_ids = [str(b) for b in npz["band_ids"]]

        if subject not in subjects:
            raise ValueError(f"Испытуемый {subject!r} не найден в {npz_path}. Доступны: {subjects}")
        if cond not in conditions:
            raise ValueError(f"Условие {cond!r} не найдено в {npz_path}. Доступны: {conditions}")

        si = subjects.index(subject)
        ci = conditions.index(cond)
        st_code = 0 if self.state == "EC" else 1
        b_idx = [band_ids.index(b) for b in self.band_names]

        dw = npz["rec_dwpli_mean"][si, ci, st_code, b_idx, :].astype(np.float32)
        ps = npz["rec_psd_mean"][si, ci, st_code, b_idx, :].astype(np.float32)

        nl: np.ndarray | None = None
        if self.nl_features:
            if "rec_nl_mean" not in npz or "nl_ids" not in npz:
                raise ValueError(
                    f"Модель требует нелинейные признаки {self.nl_features}, но их нет в {npz_path}."
                )
            avail_nl = [str(x) for x in npz["nl_ids"]]
            nl_idx = [avail_nl.index(k) for k in self.nl_features]
            nl = npz["rec_nl_mean"][si, ci, st_code, nl_idx, :].astype(np.float32)
        return dw, ps, nl

    def load_from_npz(self, npz_path: str | Path, subject: str, cond: str) -> tuple[np.ndarray, np.ndarray]:
        dw, ps, _ = self.load_features_from_npz(npz_path, subject, cond)
        return dw, ps


def generate_narrative(res: dict[str, Any]) -> str:
    """Автоматическое связное словесное описание результатов отчёта."""
    mode = res["mode"]
    parts: list[str] = []

    if mode == "single":
        p = res["probs"]
        pred = res["predicted_state"]
        conf = res["confidence"] * 100.0
        parts.append(
            f"По оценке ансамбля MiniBrainNetCNN запись «{res['label']}» ближе всего к состоянию «{pred}» "
            f"(уверенность {conf:.1f}%; профиль: fon {p['fon']*100:.1f}%, other {p['other']*100:.1f}%, own {p['own']*100:.1f}%)."
        )
        g = res["indices"]["global_dwpli"]
        occ = res["indices"]["occipital_alpha_dwpli"]
        asym_v = res["indices"]["hemi_asym_dwpli"]["value"]
        if g["percentile"] is not None:
            parts.append(
                f"Глобальная фазовая связность находится на {g['percentile']:.0f}-м перцентиле выборки ({g['band_label']}), "
                f"затылочная альфа-связность — на {occ['percentile']:.0f}-м перцентиле ({occ['band_label']})."
            )
        if asym_v > 0.03:
            parts.append(f"Полушарная асимметрия связности ({asym_v:+.3f}): преобладание правого полушария.")
        elif asym_v < -0.03:
            parts.append(f"Полушарная асимметрия связности ({asym_v:+.3f}): преобладание левого полушария.")
        else:
            parts.append(f"Внутриполушарная связность сбалансирована между полушариями ({asym_v:+.3f}).")

        notable = []
        for lb in LOBE_ORDER:
            for bn, vals in res["lobe_profile"][lb]["bands"].items():
                z = vals["strength"]["z_group"]
                if z is not None and abs(z) >= 1.5:
                    dir_w = "повышена" if z > 0 else "снижена"
                    notable.append((abs(z), f"{LOBE_NAMES_RU[lb].lower()} в диапазоне {BAND_RU.get(bn, bn)} ({dir_w}, z={z:+.2f})"))
        if notable:
            notable.sort(reverse=True)
            parts.append("Наиболее заметные отклонения связности от референсной нормы: " + "; ".join(x[1] for x in notable[:3]) + ".")
        else:
            parts.append("По укрупнённым долям коры значимых отклонений от референсной нормы (|z| >= 1.5) не выявлено.")

        nl_keys = res.get("nl_features") or []
        if nl_keys:
            nl_bits = []
            for nk in nl_keys:
                it = res["indices"].get(f"nl_{nk}")
                if it is not None:
                    pct_s = f", {_fmt_pct(it['percentile'])}" if it["percentile"] is not None else ""
                    nl_bits.append(f"{NL_LABELS_RU.get(nk, nk)}={it['value']:.4f}{pct_s}")
            if nl_bits:
                parts.append("Совместно учтённые нелинейные метрики Россо: " + "; ".join(nl_bits) + ".")
        return " ".join(parts)

    if mode == "compare":
        ra, rb = res["recording_a"], res["recording_b"]
        dp = res["delta_probs"]
        d_act = res["delta_active_prob"] * 100.0
        ti = res["transition_indices"]

        dir_str = (
            "в сторону активного состояния" if d_act > 1.0
            else ("в сторону покоя (fon)" if d_act < -1.0 else "практически без сдвига баланса фон/активность")
        )
        parts.append(
            f"При переходе «{res['name_a']} -> {res['name_b']}» нейросетевой профиль сдвинулся {dir_str} "
            f"(dP(active)={d_act:+.1f} п.п., dP(own)={dp['own']*100:+.1f} п.п., dP(other)={dp['other']*100:+.1f} п.п.; "
            f"ближайший класс: {ra['predicted_state']} -> {rb['predicted_state']})."
        )

        rec = ti["graph_reconfig_cos"]
        if rec["percentile"] is not None:
            parts.append(
                f"Глобальная перестройка топологии графа связности составила {rec['value']:.3f} "
                f"({rec['percentile']:.0f}-й перцентиль по группе — {rec['band_label']})."
            )

        occ_d = ti["delta_occipital_alpha_dwpli"]
        occ_p = ti["delta_occipital_alpha_psd"]
        occ_rel = ti["occipital_alpha_dwpli_rel_pct"]["value"]
        if occ_d["value"] < -0.005 or occ_p["value"] < -0.15:
            parts.append(
                f"В затылочной коре отмечена альфа-десинхронизация (связность {occ_d['value']:+.4f}, {occ_rel:+.1f}%; "
                f"мощность {occ_p['value']:+.3f} log-PSD)."
            )
        elif occ_d["value"] > 0.005 or occ_p["value"] > 0.15:
            parts.append(
                f"В затылочной коре отмечено усиление альфа-активности (связность {occ_d['value']:+.4f}, {occ_rel:+.1f}%; "
                f"мощность {occ_p['value']:+.3f} log-PSD)."
            )
        else:
            parts.append("Затылочная альфа-реактивность выражена слабо.")

        inc_lobes, dec_lobes = [], []
        for lb in LOBE_ORDER:
            for bn, vals in res["lobe_shifts"][lb]["bands"].items():
                st = vals["delta_strength"]
                z = st["z_group"]
                if z is not None and abs(z) >= 1.2:
                    item = (abs(z), f"{LOBE_NAMES_RU[lb].lower()} ({BAND_RU.get(bn, bn)}, z={z:+.2f})")
                    (inc_lobes if st["value"] > 0 else dec_lobes).append(item)
        if inc_lobes:
            inc_lobes.sort(reverse=True)
            parts.append("Основные зоны усиления связности: " + ", ".join(x[1] for x in inc_lobes[:3]) + ".")
        if dec_lobes:
            dec_lobes.sort(reverse=True)
            parts.append("Основные зоны ослабления связности: " + ", ".join(x[1] for x in dec_lobes[:3]) + ".")

        da = ti["delta_hemi_asym_dwpli"]["value"]
        if abs(da) >= 0.03:
            side = "вправо (усиление правополушарной связности)" if da > 0 else "влево (усиление левополушарной связности)"
            parts.append(f"Отмечен сдвиг полушарного баланса {side} ({da:+.3f}).")

        nl_keys = res.get("nl_features") or []
        if nl_keys:
            nl_bits = []
            for nk in nl_keys:
                it = ti.get(f"delta_nl_{nk}")
                if it is not None:
                    pct_s = f", {_fmt_pct(it['percentile'])}" if it["percentile"] is not None else ""
                    nl_bits.append(f"d({nk})={it['value']:+.4f}{pct_s}")
            if nl_bits:
                parts.append("Сдвиг нелинейной динамики (Россо): " + "; ".join(nl_bits) + ".")
        return " ".join(parts)

    if mode == "compare_subjects_reaction":
        r = res["reaction_similarity"]["pearson_r"]
        cos = res["reaction_similarity"]["cosine"]
        sim_txt = (
            "высокое сходство паттернов перестройки" if r >= 0.35
            else ("умеренное сходство паттернов" if r >= 0.15
                  else ("принципиально разные (ортогональные) стратегии перестройки" if r > -0.15
                        else "противоположно направленные перестройки"))
        )
        parts.append(
            f"Сравнение реакций «{res['transition']}» у испытуемых {res['subj_a']} и {res['subj_b']} показывает "
            f"{sim_txt} (корреляция r={r:+.3f}, косинусное сходство={cos:+.3f})."
        )
        rc = res["index_comparison"]["graph_reconfig_cos"]
        who = res["subj_b"] if rc["subj_b"] > rc["subj_a"] else res["subj_a"]
        parts.append(
            f"Более сильную глобальную перестройку графа демонстрирует {who} "
            f"({res['subj_a']}: {rc['subj_a']:.3f} [{_fmt_pct(rc['pct_a'])}], "
            f"{res['subj_b']}: {rc['subj_b']:.3f} [{_fmt_pct(rc['pct_b'])}])."
        )
        oa = res["index_comparison"]["delta_occipital_alpha_dwpli"]
        parts.append(
            f"Затылочная альфа-связность изменилась на {oa['subj_a']:+.4f} у {res['subj_a']} "
            f"против {oa['subj_b']:+.4f} у {res['subj_b']}."
        )
        return " ".join(parts)

    if mode == "compare_subjects_state":
        r = res["similarity"]["pearson_r"]
        parts.append(
            f"Прямое сравнение состояния «{res['cond']}» у {res['subj_a']} и {res['subj_b']}: "
            f"пространственная корреляция матриц связности r={r:+.3f}. "
            "Для сравнения именно реакции на пробу рекомендуется режим --transition fon own (с вычитанием индивидуального фона)."
        )
        return " ".join(parts)

    if mode == "compare_all_subjects":
        s = res["summary"]
        rg = s["r_graph"]
        cm = s["cos_macro"]
        scope_txt = (
            f"при переходе «{res['scope']}»"
            if res["compare_kind"] == "transition"
            else f"в состоянии «{res['scope']}»"
        )
        parts.append(
            f"Попарное сравнение всех {s['n_subjects']} испытуемых ({s['n_pairs']} пар) {scope_txt}: "
            f"медианное сходство коркового графа составило r={rg['median']:+.3f} (IQR [{rg['iqr'][0]:+.3f}; {rg['iqr'][1]:+.3f}], "
            f"диапазон от {rg['min']:+.3f} до {rg['max']:+.3f}); сходство макро-профилей — cos={cm['median']:+.3f} "
            f"(IQR [{cm['iqr'][0]:+.3f}; {cm['iqr'][1]:+.3f}])."
        )
        best_band, best_bstat = max(s["per_band_r"].items(), key=lambda kv: kv[1]["median"])
        parts.append(
            f"Наибольшая межсубъектная согласованность по ритмам отмечена в диапазоне {BAND_RU.get(best_band, best_band)} "
            f"(медиана r={best_bstat['median']:+.3f})."
        )
        top_sim = res["top_similar_graph"][0]
        top_opp = res["top_opposite_graph"][0]
        parts.append(
            f"Самая близкая пара по графу: {top_sim['sub_a']} и {top_sim['sub_b']} "
            f"(r={top_sim['r_graph']:+.3f}, макро cos={top_sim['cos_macro']:+.3f}); "
            f"самая противоположная: {top_opp['sub_a']} и {top_opp['sub_b']} (r={top_opp['r_graph']:+.3f})."
        )
        most_typ = res["typicality"][0]
        most_ind = res["typicality"][-1]
        parts.append(
            f"Ближе всего к ядру группы — {most_typ['subject']} (среднее r={most_typ['mean_r_graph']:+.3f}), "
            f"наиболее индивидуальная картина — у {most_ind['subject']} (среднее r={most_ind['mean_r_graph']:+.3f})."
        )
        return " ".join(parts)

    if mode == "cohort":
        s = res["summary"]
        g = s["graph_reconfig_cos"]
        oa = s["delta_occ_alpha_dwpli"]
        op = s["delta_occ_alpha_psd"]
        parts.append(
            f"По всей выборке (N={s['n_subjects']}) при переходе «{res['transition']}» медианная перестройка графа "
            f"составила {g['median']:.3f} (IQR [{g['iqr'][0]:.3f}; {g['iqr'][1]:.3f}])."
        )
        parts.append(
            f"Затылочная альфа-связность снизилась у {100.0 - oa['pct_positive']:.0f}% испытуемых "
            f"(медиана {oa['median']:+.4f}), затылочная альфа-мощность снизилась у {100.0 - op['pct_positive']:.0f}% "
            f"(медиана {op['median']:+.3f} log-PSD)."
        )
        profs = ", ".join(f"{k}: {v} чел." for k, v in s["profile_counts"].items())
        parts.append("Распределение типов реагирования: " + profs + ("" if profs.endswith(".") else "."))
        return " ".join(parts)

    return ""


def format_report(res: dict[str, Any], subject_in_train: bool | None = None) -> str:
    lines: list[str] = []
    mode = res["mode"]

    if subject_in_train is True:
        lines.append("[!] ВНИМАНИЕ: испытуемый входил в обучение модели (вероятности нейросети in-sample; нейрофизиологические индексы и перцентили несмещённые).")
    elif subject_in_train is False:
        lines.append("[OK] Честный out-of-sample инференс (испытуемый не участвовал в обучении).")

    if mode == "single":
        p, ps = res["probs"], res["probs_std"]
        lines.append(f"=== Анализ записи: {res['label']} ({res['state']}, {res['band_set']}, норма: {res['ref_cond']}) ===")
        lines.append("Профиль вероятностей: " + " | ".join(f"{k}={p[k]*100:.1f}% (±{ps[k]*100:.1f}%)" for k in p))
        lines.append(
            f"Ближайшее состояние: {res['predicted_state']} (уверенность {res['confidence']*100:.1f}%, энтропия {res['entropy_norm']:.2f}) | "
            f"Активное vs Фон: {res['active_vs_fon']['p_active']*100:.1f}% vs {res['active_vs_fon']['p_fon']*100:.1f}%"
        )
        lines.append("\nСловесное резюме:")
        lines.append("  " + res["narrative"])

        lines.append("\nКлассические и нелинейные ЭЭГ-индексы (vs групповая норма):")
        single_rows = list(SINGLE_INDEX_META) + [
            (f"nl_{nk}", NL_LABELS_RU.get(nk, nk), "{:.4f}")
            for nk in (res.get("nl_features") or [])
            if f"nl_{nk}" in res["indices"]
        ]
        for k, title, fmt in single_rows:
            it = res["indices"][k]
            val_s = fmt.format(it["value"])
            if it["percentile"] is not None:
                iqr = it["iqr"]
                lines.append(
                    f"  {title:44s}: {val_s:>8s} | {_fmt_pct(it['percentile']):>4s} | "
                    f"IQR [{fmt.format(iqr[0])}; {fmt.format(iqr[1])}] | {it['band_label']}"
                )
            else:
                lines.append(f"  {title:44s}: {val_s:>8s}")

        lines.append("\nПрофиль по долям мозга (средняя узловая связность dwPLI и z vs норма):")
        lines.append("  " + f"{'Доля мозга':25s}" + "".join(f"{b:>14s}" for b in res["band_summary"].keys()))
        for lb in LOBE_ORDER:
            row = f"  {LOBE_NAMES_RU[lb]:25s}"
            for bn in res["band_summary"].keys():
                st = res["lobe_profile"][lb]["bands"][bn]["strength"]
                zs = f"({st['z_group']:+.1f}z)" if st["z_group"] is not None else ""
                row += f"{st['value']:7.4f}{zs:>7s}"
            lines.append(row)

        lines.append("\nТоп-5 корковых связей по отклонению от нормы (|z|):")
        for e in res["top_edges_vs_ref"][:5]:
            lines.append(
                f"  [{e['band']:5s}] {e['roi_a_ru']} <-> {e['roi_b_ru']}: {e['dwpli']:.3f} (норма {e['ref_mean']:.3f}, z={e['z_vs_ref']:+.2f}, {e['grade']})"
            )

    elif mode == "compare":
        ra, rb = res["recording_a"], res["recording_b"]
        dp = res["delta_probs"]
        lines.append(f"=== Сравнение состояний: {res['name_a']} -> {res['name_b']} ({res['state']}, {res['band_set']}) ===")
        lines.append(f"  {res['name_a']:14s}: " + " | ".join(f"{k}={v*100:.1f}%" for k, v in ra["probs"].items()) + f"  -> {ra['predicted_state']}")
        lines.append(f"  {res['name_b']:14s}: " + " | ".join(f"{k}={v*100:.1f}%" for k, v in rb["probs"].items()) + f"  -> {rb['predicted_state']}")
        lines.append(
            "  Сдвиг (B - A):   " + " | ".join(f"dP({k})={v*100:+.1f} п.п." for k, v in dp.items())
            + f" | dP(active)={res['delta_active_prob']*100:+.1f} п.п."
        )
        lines.append("\nСловесное резюме:")
        lines.append("  " + res["narrative"])

        lines.append(f"\nИндексы перестройки (норма выборки: {res['transition_norm_ref']}):")
        trans_rows = list(TRANS_INDEX_META) + [
            (f"delta_nl_{nk}", f"Сдвиг: {NL_LABELS_RU.get(nk, nk)}", "{:+.4f}")
            for nk in (res.get("nl_features") or [])
            if f"delta_nl_{nk}" in res["transition_indices"]
        ]
        for k, title, fmt in trans_rows:
            it = res["transition_indices"][k]
            val_s = fmt.format(it["value"])
            if it["percentile"] is not None:
                iqr = it["iqr"]
                lines.append(
                    f"  {title:44s}: {val_s:>8s} | {_fmt_pct(it['percentile']):>4s} | "
                    f"IQR [{fmt.format(iqr[0])}; {fmt.format(iqr[1])}] | {it['band_label']}"
                )
            else:
                lines.append(f"  {title:44s}: {val_s:>8s}")

        lines.append("\nСдвиги по долям мозга (d узловой связности dwPLI и z vs группа):")
        bns = list(res["band_shifts"].keys())
        lines.append("  " + f"{'Доля мозга':25s}" + "".join(f"{b:>15s}" for b in bns))
        for lb in LOBE_ORDER:
            row = f"  {LOBE_NAMES_RU[lb]:25s}"
            for bn in bns:
                st = res["lobe_shifts"][lb]["bands"][bn]["delta_strength"]
                zs = f"({st['z_group']:+.1f}z)" if st["z_group"] is not None else ""
                row += f"{st['value']:+8.4f}{zs:>7s}"
            lines.append(row)

        lines.append("\nСдвиги по ритмам (B - A):")
        for b, v in res["band_shifts"].items():
            lines.append(
                f"  {b:6s}: dwPLI {v['dwpli_a']:.4f} -> {v['dwpli_b']:.4f} ({v['delta_dwpli']:+.4f}, {v['rel_change_pct']:+.1f}%, {_fmt_pct(v['delta_dwpli_pct'])}) | "
                f"перестройка={v['reconfig_cos']:.3f} | d(log-PSD)={v['delta_log_psd']:+.4f}"
            )

        lines.append("\nТоп-5 усилений связности (B > A):")
        for e in res["top_edge_increases"][:5]:
            lines.append(
                f"  [{e['band']:5s}] {e['roi_a_ru']} <-> {e['roi_b_ru']}: {e['val_a']:.3f} -> {e['val_b']:.3f} ({e['delta']:+.3f}, z={e['delta_z']:+.2f}, {e['grade']})"
            )
        lines.append("\nТоп-5 ослаблений связности (B < A):")
        for e in res["top_edge_decreases"][:5]:
            lines.append(
                f"  [{e['band']:5s}] {e['roi_a_ru']} <-> {e['roi_b_ru']}: {e['val_a']:.3f} -> {e['val_b']:.3f} ({e['delta']:+.3f}, z={e['delta_z']:+.2f}, {e['grade']})"
            )
        lines.append("\nТоп-5 зон коры по изменению мощности (log-PSD):")
        for r in res["top_roi_psd_shifts"][:5]:
            lines.append(
                f"  [{r['band']:5s}] {r['roi_ru']} [{r['lobe_ru']}]: {r['log_psd_a']:.3f} -> {r['log_psd_b']:.3f} ({r['delta']:+.3f}, z={r['delta_z']:+.2f}, {r['grade']})"
            )

    elif mode == "compare_subjects_reaction":
        sa, sb = res["subj_a"], res["subj_b"]
        sim = res["reaction_similarity"]
        lines.append(f"=== Сравнение реакций двух испытуемых: {sa} vs {sb} (переход {res['transition']}, {res['state']}) ===")
        lines.append(
            f"Сходство перестройки графа: r={sim['pearson_r']:+.3f}, cos={sim['cosine']:+.3f} | "
            "по ритмам: " + ", ".join(f"{b}={v:+.2f}" for b, v in sim["per_band_r"].items())
        )
        lines.append("\nСловесное резюме:")
        lines.append("  " + res["narrative"])

        lines.append(f"\nКлючевые индексы перестройки ({sa} vs {sb}):")
        lines.append(f"  {'Индекс':44s} | {sa:>15s} | {sb:>15s} | {'B - A':>9s}")
        for k, title, fmt in TRANS_INDEX_META:
            ic = res["index_comparison"][k]
            pa = f"({_fmt_pct(ic['pct_a'])})" if ic["pct_a"] is not None else ""
            pb = f"({_fmt_pct(ic['pct_b'])})" if ic["pct_b"] is not None else ""
            lines.append(
                f"  {title:44s} | {fmt.format(ic['subj_a']):>8s} {pa:>6s} | {fmt.format(ic['subj_b']):>8s} {pb:>6s} | {fmt.format(ic['diff_b_minus_a']):>9s}"
            )

        lines.append(f"\nТоп-5 связей с наибольшим расхождением реакций ({sb} - {sa}):")
        for e in res["top_divergent_edges"][:5]:
            lines.append(
                f"  [{e['band']:5s}] {e['roi_a_ru']} <-> {e['roi_b_ru']}: {sa}={e['delta_subj_a']:+.3f} vs {sb}={e['delta_subj_b']:+.3f} (разница {e['diff_b_minus_a']:+.3f})"
            )

    elif mode == "compare_subjects_state":
        sa, sb = res["subj_a"], res["subj_b"]
        lines.append(f"=== Прямое сравнение состояния «{res['cond']}»: {sa} vs {sb} ({res['state']}) ===")
        lines.append(f"Сходство матриц связности: r={res['similarity']['pearson_r']:+.3f}, cos={res['similarity']['cosine']:+.3f}")
        lines.append("\nСловесное резюме:")
        lines.append("  " + res["narrative"])
        lines.append(f"\nИндексы состояния ({sa} vs {sb}):")
        for k, title, fmt in SINGLE_INDEX_META:
            ic = res["index_comparison"][k]
            pa = f"({_fmt_pct(ic['pct_a'])})" if ic["pct_a"] is not None else ""
            pb = f"({_fmt_pct(ic['pct_b'])})" if ic["pct_b"] is not None else ""
            lines.append(f"  {title:44s} | {fmt.format(ic['subj_a']):>8s} {pa:>6s} | {fmt.format(ic['subj_b']):>8s} {pb:>6s}")

    elif mode == "compare_all_subjects":
        s = res["summary"]
        n_show = min(int(res.get("top_k", 5)), 5)
        title_scope = f"переход {res['scope']}" if res["compare_kind"] == "transition" else f"состояние {res['scope']}"
        lines.append(
            f"=== Попарное сравнение всех испытуемых (N={s['n_subjects']}, {s['n_pairs']} пар, {title_scope}, {res['state']}) ==="
        )
        lines.append("[i] Примечание: все матрицы сходства рассчитаны напрямую по несмещённым dwPLI и log-PSD.")
        lines.append("\nСловесное резюме:")
        lines.append("  " + res["narrative"])

        lines.append("\nРаспределение межсубъектного сходства по всем парам:")
        lines.append(f"  {'Метрика':28s} | {'Медиана':>8s} | {'IQR':>18s} | {'Min':>7s} | {'Max':>7s}")
        metric_rows = [
            ("Граф целиком (Pearson r)", s["r_graph"]),
            ("Граф целиком (cosine)", s["cos_graph"]),
            ("Макро-профиль (z-cosine)", s["cos_macro"]),
        ] + [(f"Ритм {bn:5s} (Pearson r)", s["per_band_r"][bn]) for bn in res["band_names"]]
        for label, st in metric_rows:
            iqr_s = f"[{st['iqr'][0]:+.3f}; {st['iqr'][1]:+.3f}]"
            lines.append(
                f"  {label:28s} | {st['median']:+8.3f} | {iqr_s:>18s} | {st['min']:+7.3f} | {st['max']:+7.3f}"
            )

        if "within_vs_between_profile" in s:
            wb = s["within_vs_between_profile"]
            if wb["same_profile_median_cos_macro"] is not None and wb["diff_profile_median_cos_macro"] is not None:
                lines.append(
                    f"\nВнутри одного профиля ({wb['n_same_profile_pairs']} пар) vs между профилями ({wb['n_diff_profile_pairs']} пар): "
                    f"граф r={wb['same_profile_median_r_graph']:+.3f} vs {wb['diff_profile_median_r_graph']:+.3f} | "
                    f"макро cos={wb['same_profile_median_cos_macro']:+.3f} vs {wb['diff_profile_median_cos_macro']:+.3f}"
                )

        def _fmt_pair_block(title: str, pair_list: list[dict[str, Any]]) -> None:
            lines.append(f"\n{title}:")
            for p in pair_list[:n_show]:
                b_str = " ".join(f"{bn}={p[f'r_{bn}']:+.2f}" for bn in res["band_names"])
                prof_s = ""
                if "profile_a" in p:
                    tag = "совп." if p["same_profile"] else "разн."
                    prof_s = f" | профили: {tag}"
                lines.append(
                    f"  {p['sub_a']:11s} <-> {p['sub_b']:11s} | r_граф={p['r_graph']:+.3f} | cos_макро={p['cos_macro']:+.3f} | {b_str}{prof_s}"
                )

        _fmt_pair_block(f"Топ-{n_show} самых похожих пар по графу связности", res["top_similar_graph"])
        _fmt_pair_block(f"Топ-{n_show} самых противоположных пар по графу связности", res["top_opposite_graph"])
        _fmt_pair_block(f"Топ-{n_show} самых похожих пар по макро-профилю реакции", res["top_similar_macro"])

        lines.append("\nТипичность испытуемых и ближайшие соседи (отсортировано по среднему r по графу):")
        has_prof = "profile_type" in res["typicality"][0]
        hdr_prof = " | Профиль реакции" if has_prof else ""
        lines.append(
            f"  {'ID':11s} | {'Ср. r':>7s} | {'Ср. макро':>9s} | {'Ближайший (граф)':21s} | {'Антипод (граф)':21s} | {'Ближайший (макро)':21s}{hdr_prof}"
        )
        for t in res["typicality"]:
            ng = f"{t['nearest_graph']} ({t['nearest_graph_r']:+.2f})"
            og = f"{t['opposite_graph']} ({t['opposite_graph_r']:+.2f})"
            nm = f"{t['nearest_macro']} ({t['nearest_macro_cos']:+.2f})"
            ps = f" | {t['profile_type']}" if has_prof else ""
            lines.append(
                f"  {t['subject']:11s} | {t['mean_r_graph']:+7.3f} | {t['mean_cos_macro']:+9.3f} | {ng:21s} | {og:21s} | {nm:21s}{ps}"
            )

    elif mode == "cohort":
        lines.append(f"=== Сводка по когорте (N={res['summary']['n_subjects']}, переход {res['transition']}, {res['state']}) ===")
        if res["any_in_train"]:
            lines.append("[i] Примечание: нейрофизиологические индексы и перцентили несмещённые (рассчитаны напрямую по dwPLI и log-PSD).")
        lines.append("\nСловесное резюме:")
        lines.append("  " + res["narrative"])
        lines.append("\nТаблица по испытуемым (отсортирована по силе перестройки графа):")
        lines.append(
            f"  {'ID':12s} | {'Перестр.':>13s} | {'dOccAlp':>8s} | {'dOccPSD':>8s} | {'dАсим.':>7s} | {'Главный очаг':30s} | {'Профиль реакции'}"
        )
        for r in sorted(res["rows"], key=lambda x: x["graph_reconfig_cos"], reverse=True):
            oc = f"{r['dominant_lobe']}:{r['dominant_band']}({r['dominant_sign']}{abs(r['dominant_z']):.1f}z)"
            lines.append(
                f"  {r['subject']:12s} | {r['graph_reconfig_cos']:6.3f} ({_fmt_pct(r['reconfig_pct']):>4s}) | "
                f"{r['delta_occ_alpha_dwpli']:+8.4f} | {r['delta_occ_alpha_psd']:+8.3f} | {r['delta_hemi_asym']:+7.3f} | "
                f"{oc:30s} | {r['profile_type']}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Инференс, нормативный анализ и сравнение состояний ЭЭГ (MiniBrainNetCNN)")
    parser.add_argument("--model", type=Path, default=Path("artifacts/brainnet_eo_core5.pt"))
    parser.add_argument("--npz", type=Path, default=Path("results/phase3b/dynamic_dwpli.npz"))
    parser.add_argument("--subject", type=str, default="", help="ID испытуемого (для --cond или --compare)")
    parser.add_argument("--cond", type=str, default="", help="Одна запись (fon / other / own) или состояние для --compare-all / --compare-subjects")
    parser.add_argument("--compare", nargs=2, metavar=("COND_A", "COND_B"), help="Сравнить два состояния одного испытуемого (напр.: fon own)")
    parser.add_argument("--compare-subjects", nargs=2, metavar=("SUBJ_A", "SUBJ_B"), help="Сравнить двух испытуемых")
    parser.add_argument("--compare-all", action="store_true", help="Попарное сравнение ВСЕХ испытуемых из npz (все N*(N-1)/2 пар и матрицы сходства)")
    parser.add_argument("--transition", nargs=2, metavar=("COND_A", "COND_B"), default=["fon", "own"], help="Переход для --compare-subjects, --compare-all или --cohort")
    parser.add_argument("--cohort", action="store_true", help="Сводная таблица и статистика по всем испытуемым из npz")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=None, help="Сохранить полный JSON-отчёт")
    parser.add_argument("--out-csv", type=Path, default=None, help="Сохранить таблицу в CSV (для --cohort или списка пар --compare-all)")
    parser.add_argument("--out-prefix", type=Path, default=None, help="Префикс CSV-выгрузки для --compare-all (*_pairs, *_matrix_graph, *_matrix_macro, *_typicality)")
    args = parser.parse_args()

    analyzer = EEGStateAnalyzer(args.model, device="cpu")
    in_train: bool | None = None

    if args.cohort:
        res = analyzer.analyze_cohort(args.npz, transition=(args.transition[0], args.transition[1]))
        if args.out_csv is not None:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.out_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res["rows"][0].keys()))
                w.writeheader()
                w.writerows(res["rows"])
            print(f"CSV когорты сохранён: {args.out_csv}")
    elif args.compare_all:
        if args.cond:
            res = analyzer.compare_all_subjects(args.npz, transition=None, cond=args.cond, top_k=args.top_k)
        else:
            res = analyzer.compare_all_subjects(args.npz, transition=(args.transition[0], args.transition[1]), cond=None, top_k=args.top_k)

        if args.out_csv is not None:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.out_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res["pairs"][0].keys()))
                w.writeheader()
                w.writerows(res["pairs"])
            print(f"CSV всех пар сохранён: {args.out_csv}")

        if args.out_prefix is not None:
            prefix = str(args.out_prefix)
            pairs_path = Path(f"{prefix}_pairs.csv")
            pairs_path.parent.mkdir(parents=True, exist_ok=True)
            with pairs_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res["pairs"][0].keys()))
                w.writeheader()
                w.writerows(res["pairs"])

            typ_path = Path(f"{prefix}_typicality.csv")
            with typ_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res["typicality"][0].keys()))
                w.writeheader()
                w.writerows(res["typicality"])

            mat_g_path = Path(f"{prefix}_matrix_graph.csv")
            mat_m_path = Path(f"{prefix}_matrix_macro.csv")
            _save_square_matrix_csv(mat_g_path, res["subjects"], res["r_graph_matrix"])
            _save_square_matrix_csv(mat_m_path, res["subjects"], res["cos_macro_matrix"])
            print(f"CSV попарного сравнения сохранены: {pairs_path}, {mat_g_path}, {mat_m_path}, {typ_path}")
    elif args.compare_subjects:
        sa, sb = args.compare_subjects
        if args.cond:
            res = analyzer.compare_subjects(args.npz, sa, sb, transition=None, cond=args.cond, top_k=args.top_k)
        else:
            res = analyzer.compare_subjects(args.npz, sa, sb, transition=(args.transition[0], args.transition[1]), cond=None, top_k=args.top_k)
        in_train = (sa in analyzer.train_subjects) or (sb in analyzer.train_subjects)
    elif args.compare:
        if not args.subject:
            raise ValueError("Для --compare необходимо указать --subject <ID>.")
        ca, cb = args.compare
        dw_a, ps_a, nl_a = analyzer.load_features_from_npz(args.npz, args.subject, ca)
        dw_b, ps_b, nl_b = analyzer.load_features_from_npz(args.npz, args.subject, cb)
        res = analyzer.compare_recordings(
            dw_a, ps_a, dw_b, ps_b,
            name_a=f"{args.subject}:{ca}", name_b=f"{args.subject}:{cb}",
            transition_key=f"{ca}->{cb}", top_k=args.top_k,
            nl_a=nl_a, nl_b=nl_b,
        )
        in_train = args.subject in analyzer.train_subjects
    elif args.cond:
        if not args.subject:
            raise ValueError("Для --cond необходимо указать --subject <ID>.")
        dw, ps, nl = analyzer.load_features_from_npz(args.npz, args.subject, args.cond)
        res = analyzer.analyze_recording(
            dw, ps, label=f"{args.subject}:{args.cond}", ref_cond="fon", top_k=args.top_k, nl=nl,
        )
        in_train = args.subject in analyzer.train_subjects
    else:
        raise ValueError("Укажите один из режимов: --cond, --compare, --compare-subjects, --compare-all или --cohort.")

    print(format_report(res, subject_in_train=in_train))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON сохранён: {args.out_json}")


if __name__ == "__main__":
    main()