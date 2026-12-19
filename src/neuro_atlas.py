from __future__ import annotations

from typing import Any
import numpy as np

LOBE_ORDER = ["frontal", "parietal", "temporal", "occipital", "cingulate_insula"]

LOBE_NAMES_RU = {
    "frontal": "Лобная доля",
    "parietal": "Теменная доля",
    "temporal": "Височная доля",
    "occipital": "Затылочная доля",
    "cingulate_insula": "Поясная кора и островок",
    "other": "Прочие области",
}

LOBE_SHORT_RU = {
    "frontal": "Лобная",
    "parietal": "Теменная",
    "temporal": "Височная",
    "occipital": "Затылочная",
    "cingulate_insula": "Поясная/остр.",
    "other": "Прочие",
}

NL_LABELS_RU = {
    "h_ws_morlet": "Вейвлет-энтропия Россо Morlet (H_WS)",
    "h_ws_dyadic": "Вейвлет-энтропия Россо Октавная (H_WS)",
    "h_pe": "Перестановочная энтропия (H_PE)",
    "c_mpr": "Статистическая сложность Россо (C_MPR)",
}

# Стандартный атлас Desikan-Killiany (34 корковые зоны на полушарие = 68 ROI)
DK_ATLAS: dict[str, tuple[str, str]] = {
    # Лобная доля (11)
    "superiorfrontal": ("frontal", "верхняя лобная извилина"),
    "rostralmiddlefrontal": ("frontal", "ростральная средняя лобная"),
    "caudalmiddlefrontal": ("frontal", "каудальная средняя лобная"),
    "parsopercularis": ("frontal", "покрышечная часть НЛИ"),
    "parstriangularis": ("frontal", "треугольная часть НЛИ"),
    "parsorbitalis": ("frontal", "глазничная часть НЛИ"),
    "lateralorbitofrontal": ("frontal", "латеральная орбитофронтальная"),
    "medialorbitofrontal": ("frontal", "медиальная орбитофронтальная"),
    "precentral": ("frontal", "прецентральная извилина"),
    "paracentral": ("frontal", "парацентральная долька"),
    "frontalpole": ("frontal", "лобный полюс"),
    # Теменная доля (5)
    "superiorparietal": ("parietal", "верхняя теменная долька"),
    "inferiorparietal": ("parietal", "нижняя теменная долька"),
    "supramarginal": ("parietal", "надкраевая извилина"),
    "postcentral": ("parietal", "постцентральная извилина"),
    "precuneus": ("parietal", "предклинье"),
    # Височная доля (9)
    "superiortemporal": ("temporal", "верхняя височная извилина"),
    "middletemporal": ("temporal", "средняя височная извилина"),
    "inferiortemporal": ("temporal", "нижняя височная извилина"),
    "bankssts": ("temporal", "берега верхней височной борозды"),
    "fusiform": ("temporal", "веретенообразная извилина"),
    "transversetemporal": ("temporal", "поперечная височная (Гешля)"),
    "entorhinal": ("temporal", "энторинальная кора"),
    "temporalpole": ("temporal", "височный полюс"),
    "parahippocampal": ("temporal", "парагиппокампальная извилина"),
    # Затылочная доля (4)
    "lateraloccipital": ("occipital", "латеральная затылочная кора"),
    "lingual": ("occipital", "язычная извилина"),
    "cuneus": ("occipital", "клин"),
    "pericalcarine": ("occipital", "перикалькаринная (шпорная) кора"),
    # Поясная кора и островок (5)
    "rostralanteriorcingulate": ("cingulate_insula", "ростральная передняя поясная"),
    "caudalanteriorcingulate": ("cingulate_insula", "каудальная передняя поясная"),
    "posteriorcingulate": ("cingulate_insula", "задняя поясная кора"),
    "isthmuscingulate": ("cingulate_insula", "перешеек поясной извилины"),
    "insula": ("cingulate_insula", "островковая кора"),
}


def parse_roi(roi_name: str) -> dict[str, str]:
    """Разбирает имя ROI из Desikan-Killiany (напр. 'fusiform-rh' или 'fusiform_rh')."""
    s = roi_name.strip().lower()
    hemi = "unknown"
    base = s
    for sep in ("-", "_"):
        if s.endswith(f"{sep}lh"):
            hemi = "lh"
            base = s[: -len(sep) - 2]
            break
        if s.endswith(f"{sep}rh"):
            hemi = "rh"
            base = s[: -len(sep) - 2]
            break
        if s.startswith(f"lh{sep}"):
            hemi = "lh"
            base = s[len(sep) + 2 :]
            break
        if s.startswith(f"rh{sep}"):
            hemi = "rh"
            base = s[len(sep) + 2 :]
            break

    lobe, ru_base = DK_ATLAS.get(base, ("other", roi_name))
    hemi_short = "лев." if hemi == "lh" else ("прав." if hemi == "rh" else "")
    ru_full = f"{ru_base} ({hemi_short})" if hemi_short else ru_base
    return {
        "raw": roi_name,
        "base": base,
        "hemi": hemi,
        "lobe": lobe,
        "lobe_ru": LOBE_NAMES_RU[lobe],
        "name_ru": ru_full,
    }


def build_roi_masks(roi_names: list[str], triu_i: np.ndarray, triu_j: np.ndarray) -> dict[str, Any]:
    """Предрасчитывает булевы маски долей, полушарий и типов рёбер (LH-LH, RH-RH, LH-RH)."""
    parsed = [parse_roi(r) for r in roi_names]
    hemis = [p["hemi"] for p in parsed]
    lobes = [p["lobe"] for p in parsed]

    lh_mask = np.array([h == "lh" for h in hemis], dtype=bool)
    rh_mask = np.array([h == "rh" for h in hemis], dtype=bool)
    lobe_masks = {lb: np.array([x == lb for x in lobes], dtype=bool) for lb in LOBE_ORDER}
    lobe_hemi_masks = {
        (lb, hm): np.array([(x == lb and h == hm) for x, h in zip(lobes, hemis)], dtype=bool)
        for lb in LOBE_ORDER
        for hm in ("lh", "rh")
    }

    hi = np.array([hemis[i] for i in triu_i])
    hj = np.array([hemis[j] for j in triu_j])
    edge_lh_lh = (hi == "lh") & (hj == "lh")
    edge_rh_rh = (hi == "rh") & (hj == "rh")
    edge_inter = ((hi == "lh") & (hj == "rh")) | ((hi == "rh") & (hj == "lh"))
    occ = lobe_masks["occipital"]
    edge_occ_occ = occ[triu_i] & occ[triu_j]

    return {
        "parsed": parsed,
        "lh_mask": lh_mask,
        "rh_mask": rh_mask,
        "lobe_masks": lobe_masks,
        "lobe_hemi_masks": lobe_hemi_masks,
        "edge_lh_lh": edge_lh_lh,
        "edge_rh_rh": edge_rh_rh,
        "edge_inter": edge_inter,
        "edge_occ_occ": edge_occ_occ,
    }


def z_grade(z: float) -> str:
    """Стандартная градация силы эффекта по |z|."""
    az = abs(float(z))
    if az < 1.0:
        return "в пределах нормы"
    if az < 2.0:
        return "умеренный сдвиг"
    if az < 3.0:
        return "выраженный сдвиг"
    return "высокозначимый сдвиг"


def percentile_rank(val: float, ref_values: np.ndarray) -> float:
    """Ранговый перцентиль значения (0..100) относительно группового распределения."""
    arr = np.asarray(ref_values, dtype=np.float64)
    if arr.size == 0:
        return 50.0
    below = np.sum(arr < val)
    equal = np.sum(arr == val)
    return float(100.0 * (below + 0.5 * equal) / arr.size)


def pct_band_label(pct: float) -> str:
    """Словесная оценка положения в выборке (коридор нормы P25–P75)."""
    if pct < 10.0:
        return "значительно ниже нормы (<P10)"
    if pct < 25.0:
        return "ниже среднего (P10–P25)"
    if pct <= 75.0:
        return "в коридоре нормы (P25–P75)"
    if pct <= 90.0:
        return "выше среднего (P75–P90)"
    return "значительно выше нормы (>P90)"


def compute_single_indices(
    edges: np.ndarray,
    mat: np.ndarray,
    psd: np.ndarray,
    band_names: list[str],
    masks: dict[str, Any],
    nl: np.ndarray | None = None,
    nl_names: list[str] | None = None,
) -> dict[str, Any]:
    """Нейрофизиологические индексы одной записи (dwPLI + log-PSD + опционально метрики Россо)."""
    n_roi = mat.shape[-1]
    strength = mat.sum(axis=2) / float(n_roi - 1)

    m_lh = float(edges[:, masks["edge_lh_lh"]].mean()) if masks["edge_lh_lh"].any() else 0.0
    m_rh = float(edges[:, masks["edge_rh_rh"]].mean()) if masks["edge_rh_rh"].any() else 0.0
    m_inter = float(edges[:, masks["edge_inter"]].mean()) if masks["edge_inter"].any() else 0.0
    m_intra = 0.5 * (m_lh + m_rh)
    inter_intra_ratio = float(m_inter / max(abs(m_intra), 1e-6))
    hemi_asym_dwpli = float((m_rh - m_lh) / max(abs(m_rh) + abs(m_lh), 1e-6))

    alpha_idx = band_names.index("alpha") if "alpha" in band_names else 0
    fr_lh = masks["lobe_hemi_masks"][("frontal", "lh")]
    fr_rh = masks["lobe_hemi_masks"][("frontal", "rh")]
    faa = float(psd[alpha_idx, fr_rh].mean() - psd[alpha_idx, fr_lh].mean()) if (fr_lh.any() and fr_rh.any()) else 0.0

    occ_mask = masks["lobe_masks"]["occipital"]
    occ_alpha_dwpli = float(edges[alpha_idx, masks["edge_occ_occ"]].mean()) if masks["edge_occ_occ"].any() else 0.0
    occ_alpha_strength = float(strength[alpha_idx, occ_mask].mean()) if occ_mask.any() else 0.0
    occ_alpha_psd = float(psd[alpha_idx, occ_mask].mean()) if occ_mask.any() else 0.0

    use_nl = nl is not None and bool(nl_names)
    lobe_strength: dict[str, dict[str, float]] = {}
    lobe_psd: dict[str, dict[str, float]] = {}
    lobe_nl: dict[str, dict[str, float]] = {}
    for lb in LOBE_ORDER:
        m = masks["lobe_masks"][lb]
        lobe_strength[lb] = {
            b_name: float(strength[b, m].mean()) if m.any() else 0.0
            for b, b_name in enumerate(band_names)
        }
        lobe_psd[lb] = {
            b_name: float(psd[b, m].mean()) if m.any() else 0.0
            for b, b_name in enumerate(band_names)
        }
        if use_nl:
            assert nl is not None and nl_names is not None
            lobe_nl[lb] = {
                n_name: float(nl[k, m].mean()) if m.any() else 0.0
                for k, n_name in enumerate(nl_names)
            }

    scalars = {
        "global_dwpli": float(edges.mean()),
        "global_log_psd": float(psd.mean()),
        "lh_intra_dwpli": m_lh,
        "rh_intra_dwpli": m_rh,
        "inter_hemi_dwpli": m_inter,
        "inter_intra_ratio": inter_intra_ratio,
        "hemi_asym_dwpli": hemi_asym_dwpli,
        "frontal_alpha_asymmetry": faa,
        "occipital_alpha_dwpli": occ_alpha_dwpli,
        "occipital_alpha_strength": occ_alpha_strength,
        "occipital_alpha_psd": occ_alpha_psd,
    }
    for b, b_name in enumerate(band_names):
        scalars[f"band_{b_name}_dwpli"] = float(edges[b].mean())
        scalars[f"band_{b_name}_psd"] = float(psd[b].mean())

    if use_nl:
        assert nl is not None and nl_names is not None
        for k, n_name in enumerate(nl_names):
            scalars[f"nl_{n_name}"] = float(nl[k].mean())

    return {
        "scalars": scalars,
        "lobe_strength": lobe_strength,
        "lobe_psd": lobe_psd,
        "lobe_nl": lobe_nl,
        "strength_matrix": strength,
    }


def compute_transition_indices(
    edges_a: np.ndarray,
    mat_a: np.ndarray,
    psd_a: np.ndarray,
    edges_b: np.ndarray,
    mat_b: np.ndarray,
    psd_b: np.ndarray,
    band_names: list[str],
    masks: dict[str, Any],
    nl_a: np.ndarray | None = None,
    nl_b: np.ndarray | None = None,
    nl_names: list[str] | None = None,
) -> dict[str, Any]:
    """Индексы перестройки состояния (B минус A): граф, альфа-реактивность, асимметрия, нелинейная динамика."""
    use_nl = nl_a is not None and nl_b is not None and bool(nl_names)
    idx_a = compute_single_indices(
        edges_a, mat_a, psd_a, band_names, masks,
        nl=nl_a if use_nl else None, nl_names=nl_names if use_nl else None,
    )
    idx_b = compute_single_indices(
        edges_b, mat_b, psd_b, band_names, masks,
        nl=nl_b if use_nl else None, nl_names=nl_names if use_nl else None,
    )

    va = edges_a.reshape(-1).astype(np.float64)
    vb = edges_b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    cos_sim = float(np.dot(va, vb) / max(na * nb, 1e-12))
    graph_reconfig_cos = float(1.0 - np.clip(cos_sim, -1.0, 1.0))
    graph_reconfig_rel_l2 = float(np.linalg.norm(vb - va) / max(na, 1e-12))

    per_band_reconfig: dict[str, float] = {}
    for b, b_name in enumerate(band_names):
        ba, bb = edges_a[b].astype(np.float64), edges_b[b].astype(np.float64)
        c = float(np.dot(ba, bb) / max(np.linalg.norm(ba) * np.linalg.norm(bb), 1e-12))
        per_band_reconfig[b_name] = float(1.0 - np.clip(c, -1.0, 1.0))

    sa, sb = idx_a["scalars"], idx_b["scalars"]
    occ_a = sa["occipital_alpha_dwpli"]
    occ_b = sb["occipital_alpha_dwpli"]
    occ_alpha_rel_pct = float(100.0 * (occ_b - occ_a) / max(abs(occ_a), 1e-6))

    scalars = {
        "graph_reconfig_cos": graph_reconfig_cos,
        "graph_reconfig_rel_l2": graph_reconfig_rel_l2,
        "delta_global_dwpli": sb["global_dwpli"] - sa["global_dwpli"],
        "delta_global_log_psd": sb["global_log_psd"] - sa["global_log_psd"],
        "delta_inter_intra_ratio": sb["inter_intra_ratio"] - sa["inter_intra_ratio"],
        "delta_hemi_asym_dwpli": sb["hemi_asym_dwpli"] - sa["hemi_asym_dwpli"],
        "delta_frontal_alpha_asymmetry": sb["frontal_alpha_asymmetry"] - sa["frontal_alpha_asymmetry"],
        "delta_occipital_alpha_dwpli": occ_b - occ_a,
        "occipital_alpha_dwpli_rel_pct": occ_alpha_rel_pct,
        "delta_occipital_alpha_strength": sb["occipital_alpha_strength"] - sa["occipital_alpha_strength"],
        "delta_occipital_alpha_psd": sb["occipital_alpha_psd"] - sa["occipital_alpha_psd"],
    }
    for b_name in band_names:
        scalars[f"delta_band_{b_name}_dwpli"] = sb[f"band_{b_name}_dwpli"] - sa[f"band_{b_name}_dwpli"]
        scalars[f"delta_band_{b_name}_psd"] = sb[f"band_{b_name}_psd"] - sa[f"band_{b_name}_psd"]
        scalars[f"reconfig_cos_{b_name}"] = per_band_reconfig[b_name]

    if use_nl:
        assert nl_names is not None
        for n_name in nl_names:
            scalars[f"delta_nl_{n_name}"] = sb[f"nl_{n_name}"] - sa[f"nl_{n_name}"]

    lobe_strength_delta: dict[str, dict[str, float]] = {}
    lobe_psd_delta: dict[str, dict[str, float]] = {}
    lobe_nl_delta: dict[str, dict[str, float]] = {}
    for lb in LOBE_ORDER:
        lobe_strength_delta[lb] = {
            b_name: idx_b["lobe_strength"][lb][b_name] - idx_a["lobe_strength"][lb][b_name]
            for b_name in band_names
        }
        lobe_psd_delta[lb] = {
            b_name: idx_b["lobe_psd"][lb][b_name] - idx_a["lobe_psd"][lb][b_name]
            for b_name in band_names
        }
        if use_nl:
            assert nl_names is not None
            lobe_nl_delta[lb] = {
                n_name: idx_b["lobe_nl"][lb][n_name] - idx_a["lobe_nl"][lb][n_name]
                for n_name in nl_names
            }

    return {
        "scalars": scalars,
        "per_band_reconfig": per_band_reconfig,
        "lobe_strength_delta": lobe_strength_delta,
        "lobe_psd_delta": lobe_psd_delta,
        "lobe_nl_delta": lobe_nl_delta,
        "idx_a": idx_a,
        "idx_b": idx_b,
    }