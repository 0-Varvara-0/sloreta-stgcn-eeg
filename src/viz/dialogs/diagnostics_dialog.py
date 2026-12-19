from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
)

from src.inference import BAND_RU, SINGLE_INDEX_META, TRANS_INDEX_META
from src.neuro_atlas import LOBE_NAMES_RU, LOBE_ORDER, NL_LABELS_RU
from src.viz.i18n import tr

_STATE_RU: dict[str, tuple[str, str]] = {
    "fon": ("Фон / покой (fon)", "#64748b"),
    "other": ("Внешняя / чужая стимуляция (other)", "#0284c7"),
    "own": ("Собственная / целевая активность (own)", "#059669"),
}

_CSS = """
body {
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
    color: #1e293b;
    background-color: #ffffff;
    margin: 12px 14px;
    line-height: 1.45;
}
h1 { font-size: 18px; color: #0f172a; margin: 0 0 8px 0; }
h2 { font-size: 14px; color: #0f172a; margin: 16px 0 6px 0; border-bottom: 1px solid #e2e8f0; padding-bottom: 3px; }
.meta { color: #475569; font-size: 12px; margin-bottom: 10px; }
.badge-ok { background:#dcfce7; color:#166534; padding:2px 8px; border-radius:10px; font-weight:600; font-size:11px; }
.badge-warn { background:#fef3c7; color:#92400e; padding:2px 8px; border-radius:10px; font-weight:600; font-size:11px; }
.badge-info { background:#e0f2fe; color:#075985; padding:2px 8px; border-radius:10px; font-weight:600; font-size:11px; }
.callout {
    background-color: #f0f9ff;
    border-left: 4px solid #0284c7;
    padding: 10px 12px;
    margin: 10px 0;
    border-radius: 4px;
}
.glossary {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 8px 12px;
    margin-top: 14px;
    border-radius: 6px;
    font-size: 11.5px;
    color: #475569;
}
table.kpi { width: 100%; border-collapse: separate; border-spacing: 6px 0; margin: 8px -6px; }
table.kpi td {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 10px;
    vertical-align: top;
}
.kpi-title { font-size: 11px; color: #64748b; }
.kpi-val { font-size: 17px; font-weight: 700; color: #0f172a; margin-top: 2px; }
.kpi-sub { font-size: 11px; color: #475569; margin-top: 2px; }
table.data { width: 100%; border-collapse: collapse; margin: 6px 0 12px 0; font-size: 12px; }
table.data th {
    background: #f1f5f9;
    color: #334155;
    text-align: left;
    padding: 6px 8px;
    border: 1px solid #cbd5e1;
    font-weight: 600;
}
table.data td { padding: 5px 8px; border: 1px solid #e2e8f0; }
table.data tr:nth-child(even) td { background: #fafafa; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.pos { color: #047857; font-weight: 600; }
.neg { color: #b91c1c; font-weight: 600; }
.bar-wrap { background: #e2e8f0; width: 140px; height: 12px; border-radius: 6px; }
"""


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _state_label(code: str) -> str:
    return _STATE_RU.get(code, (code, "#334155"))[0]


def _state_color(code: str) -> str:
    return _STATE_RU.get(code, (code, "#334155"))[1]


def _sim_cell_bg(val: float) -> str:
    if val >= 0.70:
        return "#bbf7d0"
    if val >= 0.40:
        return "#dcfce7"
    if val >= 0.15:
        return "#f0fdf4"
    if val <= -0.25:
        return "#fecaca"
    if val < 0.0:
        return "#fef2f2"
    return "#ffffff"


def _prob_bars_html(probs: dict[str, float]) -> str:
    rows = []
    for key in ("fon", "other", "own"):
        if key not in probs:
            continue
        pct = max(0.0, min(100.0, float(probs[key]) * 100.0))
        color = _state_color(key)
        fill_w = max(2, int(round(pct * 1.8)))
        rows.append(
            f"<tr>"
            f"<td style='width:240px;'><b>{_esc(_state_label(key))}</b></td>"
            f"<td style='width:200px;'>"
            f"<table style='width:180px;border-collapse:collapse;background:#e2e8f0;'><tr>"
            f"<td style='width:{fill_w}px;height:12px;background:{color};border:none;padding:0;'></td>"
            f"<td style='border:none;padding:0;'></td>"
            f"</tr></table></td>"
            f"<td class='num' style='width:65px;'><b>{pct:.1f}%</b></td>"
            f"</tr>"
        )
    return f"<table class='data'>{''.join(rows)}</table>"


def _norm_badge(pct: float | None, label: str | None) -> str:
    if pct is None:
        return "<span class='badge-info'>—</span>"
    txt = f"P{pct:.0f}" + (f" · {label}" if label else "")
    if pct < 15.0 or pct > 85.0:
        return f"<span class='badge-warn'>{_esc(txt)}</span>"
    return f"<span class='badge-ok'>{_esc(txt)}</span>"


def _sim_matrix_html(names: list[str], mat: list[list[float]], title: str) -> str:
    hdr = "<tr><th>Запись</th>" + "".join(f"<th>{_esc(n[:14])}</th>" for n in names) + "</tr>"
    body = []
    for i, name in enumerate(names):
        cells = [f"<td><b>{_esc(name[:18])}</b></td>"]
        for j, val in enumerate(mat[i]):
            v = float(val)
            if i == j:
                cells.append("<td class='num' style='background:#f1f5f9;color:#94a3b8;'>1.00</td>")
            else:
                bg = _sim_cell_bg(v)
                cells.append(f"<td class='num' style='background:{bg};'>{v:+.2f}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<h2>{_esc(title)}</h2><table class='data'>{hdr}{''.join(body)}</table>"


def _render_single_html(res: dict[str, Any]) -> str:
    pred = str(res["predicted_state"])
    conf = float(res["confidence"]) * 100.0
    p_act = float(res["active_vs_fon"]["p_active"]) * 100.0
    g_dw = res["indices"]["global_dwpli"]
    occ_a = res["indices"]["occipital_alpha_dwpli"]

    kpi = (
        "<table class='kpi'><tr>"
        f"<td><div class='kpi-title'>Оценка состояния (ИИ)</div>"
        f"<div class='kpi-val' style='color:{_state_color(pred)};'>{_esc(_state_label(pred))}</div>"
        f"<div class='kpi-sub'>Уверенность: {conf:.1f}% · энтропия: {res['entropy_norm']:.2f}</div></td>"
        f"<td><div class='kpi-title'>Активность vs Покой</div>"
        f"<div class='kpi-val'>{p_act:.1f}%</div>"
        f"<div class='kpi-sub'>Фон (покой): {100.0 - p_act:.1f}%</div></td>"
        f"<td><div class='kpi-title'>Глобальная связность (dwPLI)</div>"
        f"<div class='kpi-val'>{g_dw['value']:.4f}</div>"
        f"<div class='kpi-sub'>{_norm_badge(g_dw['percentile'], g_dw['band_label'])}</div></td>"
        f"<td><div class='kpi-title'>Затылочная альфа-связность</div>"
        f"<div class='kpi-val'>{occ_a['value']:.4f}</div>"
        f"<div class='kpi-sub'>{_norm_badge(occ_a['percentile'], occ_a['band_label'])}</div></td>"
        "</tr></table>"
    )

    callout = (
        "<div class='callout'><b>Что это означает:</b><br>"
        f"{_esc(res.get('narrative', ''))}</div>"
    )

    probs_block = "<h2>Распределение вероятностей состояний</h2>" + _prob_bars_html(res["probs"])

    # Таблица индексов
    idx_rows = list(SINGLE_INDEX_META) + [
        (f"nl_{nk}", NL_LABELS_RU.get(nk, nk), "{:.4f}")
        for nk in (res.get("nl_features") or [])
        if f"nl_{nk}" in res["indices"]
    ]
    tr_idx = []
    for k, title, fmt in idx_rows:
        it = res["indices"][k]
        iqr_s = f"[{fmt.format(it['iqr'][0])}; {fmt.format(it['iqr'][1])}]" if it["iqr"] else "—"
        tr_idx.append(
            f"<tr><td>{_esc(title)}</td>"
            f"<td class='num'><b>{fmt.format(it['value'])}</b></td>"
            f"<td class='num'>{iqr_s}</td>"
            f"<td>{_norm_badge(it['percentile'], it['band_label'])}</td></tr>"
        )
    idx_table = (
        "<h2>Ключевые нейрофизиологические индексы (относительно нормы выборки)</h2>"
        "<table class='data'><tr><th>Показатель</th><th class='num'>Значение</th>"
        "<th class='num'>Норма (IQR)</th><th>Положение в группе</th></tr>"
        + "".join(tr_idx)
        + "</table>"
    )

    # Доли мозга
    bands = list(res["band_summary"].keys())
    l_hdr = "<tr><th>Доля коры</th>" + "".join(f"<th class='num'>{_esc(BAND_RU.get(b, b))}</th>" for b in bands) + "</tr>"
    l_rows = []
    for lb in LOBE_ORDER:
        cells = [f"<td><b>{_esc(LOBE_NAMES_RU[lb])}</b></td>"]
        for bn in bands:
            st = res["lobe_profile"][lb]["bands"][bn]["strength"]
            z = st["z_group"]
            z_html = ""
            if z is not None:
                cls = "pos" if z >= 1.5 else ("neg" if z <= -1.5 else "")
                z_html = f" <span class='{cls}'>({z:+.1f}z)</span>"
            cells.append(f"<td class='num'>{st['value']:.3f}{z_html}</td>")
        l_rows.append("<tr>" + "".join(cells) + "</tr>")
    lobe_table = (
        "<h2>Активность связности по долям мозга (dwPLI и z-отклонение от нормы)</h2>"
        f"<table class='data'>{l_hdr}{''.join(l_rows)}</table>"
    )

    # Топ-5 связей
    e_rows = []
    for e in res.get("top_edges_vs_ref", [])[:6]:
        cls = "pos" if e["z_vs_ref"] > 0 else "neg"
        e_rows.append(
            f"<tr><td>{_esc(BAND_RU.get(e['band'], e['band']))}</td>"
            f"<td>{_esc(e['roi_a_ru'])} ↔ {_esc(e['roi_b_ru'])}</td>"
            f"<td class='num'>{e['dwpli']:.3f}</td>"
            f"<td class='num'>{e['ref_mean']:.3f}</td>"
            f"<td class='num'><span class='{cls}'>{e['z_vs_ref']:+.2f}</span> ({_esc(e['grade'])})</td></tr>"
        )
    edges_table = (
        "<h2>Наиболее выделяющиеся корковые связи</h2>"
        "<table class='data'><tr><th>Ритм</th><th>Пара зон</th>"
        "<th class='num'>dwPLI</th><th class='num'>Норма</th><th class='num'>Отклонение (z)</th></tr>"
        + "".join(e_rows)
        + "</table>"
    )

    return kpi + callout + probs_block + idx_table + lobe_table + edges_table


def _render_session_multi_html(res: dict[str, Any]) -> str:
    n = int(res["n_files"])
    med_r = float(res["median_r_graph"])
    files = list(res["files"])
    pairs = list(res["pairs"])
    pipe = res.get("pipeline", {})
    used_ai = bool(pipe.get("used_ai"))

    top_sim = pairs[0] if pairs else None
    top_diff = pairs[-1] if pairs else None
    focus_name = str(res.get("focus_name") or "")

    kpi = (
        "<table class='kpi'><tr>"
        f"<td><div class='kpi-title'>Сравниваемых файлов</div>"
        f"<div class='kpi-val'>{n}</div>"
        f"<div class='kpi-sub'>Сегмент: {_esc(res['segment'])}</div></td>"
        f"<td><div class='kpi-title'>Согласованность группы</div>"
        f"<div class='kpi-val'>r = {med_r:+.3f}</div>"
        f"<div class='kpi-sub'>Медиана сходства графов</div></td>"
        f"<td><div class='kpi-title'>Самая близкая пара</div>"
        f"<div class='kpi-val'>{top_sim['r_graph']:+.2f}</div>"
        f"<div class='kpi-sub'>{_esc(top_sim['file_a'][:16])} ↔ {_esc(top_sim['file_b'][:16])}</div></td>"
        f"<td><div class='kpi-title'>Наибольшее отличие</div>"
        f"<div class='kpi-val'>{top_diff['r_graph']:+.2f}</div>"
        f"<div class='kpi-sub'>{_esc(top_diff['file_a'][:16])} ↔ {_esc(top_diff['file_b'][:16])}</div></td>"
        "</tr></table>"
    )

    callout = (
        "<div class='callout'><b>Итоговый вывод по выбранным записям:</b><br>"
        f"{_esc(res.get('narrative', ''))}</div>"
    )

    # Сводная таблица по каждому файлу
    has_algo = any("algo" in f for f in files)
    has_graph = any("graph" in f for f in files)
    hdr_cols = ["<th>Запись</th>"]
    if used_ai:
        hdr_cols.append("<th>Прогноз ИИ</th>")
        hdr_cols.append("<th class='num'>Активность</th>")
    if has_graph:
        g_lbl = pipe.get("graph_band_label") or "dwPLI"
        hdr_cols.append(f"<th class='num'>Граф ({_esc(g_lbl)})<br>dwPLI / Eff / Clust</th>")
    if has_algo:
        a_lbl = files[0]["algo"]["label"]
        hdr_cols.append(f"<th class='num'>{_esc(a_lbl)}</th>")
    hdr_cols.append("<th class='num'>Типичность<br>(ср. r)</th>")

    f_rows = []
    for f in files:
        is_focus = focus_name and f["name"] == focus_name
        name_html = f"<b>★ {_esc(f['name'])}</b>" if is_focus else f"<b>{_esc(f['name'])}</b>"
        cells = [f"<td>{name_html}<br><span style='color:#64748b;font-size:11px;'>{_esc(f['segment_used'])}</span></td>"]
        if used_ai:
            ai = f["ai"]
            st = ai["predicted_state"]
            cells.append(
                f"<td><span style='color:{_state_color(st)};font-weight:600;'>{_esc(_state_label(st))}</span>"
                f"<br><span style='font-size:11px;color:#475569;'>увер. {ai['confidence']*100:.1f}%</span></td>"
            )
            cells.append(f"<td class='num'><b>{ai['p_active']*100:.1f}%</b></td>")
        if has_graph:
            g = f["graph"]
            cells.append(
                f"<td class='num'>{g['mean_conn']:.4f} / {g['global_efficiency']:.3f} / {g['mean_clustering']:.3f}</td>"
            )
        if has_algo:
            a = f["algo"]
            cells.append(
                f"<td class='num'><b>{a['global_mean']:.3f}</b> {_esc(a['unit'])}"
                f"<br><span style='font-size:11px;color:#64748b;'>топ: {_esc(a['top_roi'][:22])}</span></td>"
            )
        cells.append(f"<td class='num'><b>{f['mean_r_graph']:+.3f}</b></td>")
        f_rows.append("<tr>" + "".join(cells) + "</tr>")

    summary_table = (
        "<h2>Сводная оценка каждого выбранного файла</h2>"
        f"<table class='data'><tr>{''.join(hdr_cols)}</tr>{''.join(f_rows)}</table>"
    )

    # Фокус-таблица (если выбран режим "Один опорный против остальных")
    focus_block = ""
    f_cmps = list(res.get("focus_comparisons") or [])
    if focus_name and f_cmps:
        fc_rows = []
        for fc in f_cmps:
            extra = []
            if "delta_active_pp" in fc:
                extra.append(f"Δактивность: {fc['delta_active_pp']:+.1f} п.п. ({fc.get('state_other', '')})")
            if "delta_eff" in fc:
                extra.append(f"Δэффект. графа: {fc['delta_eff']:+.4f}")
            if "delta_algo" in fc:
                extra.append(f"Δалгоритм: {fc['delta_algo']:+.3f}")
            fc_rows.append(
                f"<tr><td><b>{_esc(fc['name'])}</b></td>"
                f"<td class='num' style='background:{_sim_cell_bg(fc['r_graph'])};'><b>{fc['r_graph']:+.3f}</b></td>"
                f"<td class='num'>{fc['cos_macro']:+.3f}</td>"
                f"<td>{_esc(' · '.join(extra) if extra else '—')}</td></tr>"
            )
        focus_block = (
            f"<h2>Сравнение опорного файла «{_esc(focus_name)}» с остальными</h2>"
            "<table class='data'><tr><th>Сравниваемый файл</th><th class='num'>Сходство графа (r)</th>"
            "<th class='num'>Сходство профиля</th><th>Ключевые отличия (файл − опорный)</th></tr>"
            + "".join(fc_rows)
            + "</table>"
        )

    sim_mat = _sim_matrix_html(res["names"], res["r_graph_matrix"], "Матрица попарного сходства графов (Pearson r)")

    pair_rows = []
    for p in pairs[:10]:
        pair_rows.append(
            f"<tr><td>{_esc(p['file_a'])}</td><td>{_esc(p['file_b'])}</td>"
            f"<td class='num' style='background:{_sim_cell_bg(p['r_graph'])};'><b>{p['r_graph']:+.3f}</b></td>"
            f"<td class='num'>{p['cos_macro']:+.3f}</td></tr>"
        )
    pairs_table = (
        "<h2>Рейтинг пар по сходству</h2>"
        "<table class='data'><tr><th>Файл A</th><th>Файл B</th>"
        "<th class='num'>Граф (r)</th><th class='num'>Макро-профиль (cos)</th></tr>"
        + "".join(pair_rows)
        + "</table>"
    )

    return kpi + callout + summary_table + focus_block + sim_mat + pairs_table


def _render_compare_html(res: dict[str, Any]) -> str:
    ra, rb = res["recording_a"], res["recording_b"]
    d_act = float(res["delta_active_prob"]) * 100.0
    ti = res["transition_indices"]
    rec = ti["graph_reconfig_cos"]
    occ_d = ti["delta_occipital_alpha_dwpli"]

    kpi = (
        "<table class='kpi'><tr>"
        f"<td><div class='kpi-title'>Состояние до → после</div>"
        f"<div class='kpi-val'>{_esc(ra['predicted_state'])} → {_esc(rb['predicted_state'])}</div>"
        f"<div class='kpi-sub'>{_esc(res['name_a'])} → {_esc(res['name_b'])}</div></td>"
        f"<td><div class='kpi-title'>Сдвиг активности</div>"
        f"<div class='kpi-val {'pos' if d_act >= 0 else 'neg'}'>{d_act:+.1f} п.п.</div>"
        f"<div class='kpi-sub'>Вероятность активного состояния</div></td>"
        f"<td><div class='kpi-title'>Перестройка графа</div>"
        f"<div class='kpi-val'>{rec['value']:.3f}</div>"
        f"<div class='kpi-sub'>{_norm_badge(rec['percentile'], rec['band_label'])}</div></td>"
        f"<td><div class='kpi-title'>Затылочная альфа (ΔdwPLI)</div>"
        f"<div class='kpi-val'>{occ_d['value']:+.4f}</div>"
        f"<div class='kpi-sub'>{_norm_badge(occ_d['percentile'], occ_d['band_label'])}</div></td>"
        "</tr></table>"
    )
    callout = f"<div class='callout'><b>Интерпретация перехода:</b><br>{_esc(res.get('narrative', ''))}</div>"

    t_rows = []
    all_meta = list(TRANS_INDEX_META) + [
        (f"delta_nl_{nk}", f"Сдвиг: {NL_LABELS_RU.get(nk, nk)}", "{:+.4f}")
        for nk in (res.get("nl_features") or [])
        if f"delta_nl_{nk}" in ti
    ]
    for k, title, fmt in all_meta:
        it = ti[k]
        t_rows.append(
            f"<tr><td>{_esc(title)}</td>"
            f"<td class='num'><b>{fmt.format(it['value'])}</b></td>"
            f"<td>{_norm_badge(it['percentile'], it['band_label'])}</td></tr>"
        )
    idx_tbl = (
        "<h2>Индексы перестройки (B − A)</h2>"
        "<table class='data'><tr><th>Показатель</th><th class='num'>Сдвиг</th><th>Перцентиль в выборке</th></tr>"
        + "".join(t_rows)
        + "</table>"
    )

    e_inc = "".join(
        f"<tr><td>{_esc(BAND_RU.get(e['band'], e['band']))}</td>"
        f"<td>{_esc(e['roi_a_ru'])} ↔ {_esc(e['roi_b_ru'])}</td>"
        f"<td class='num pos'>{e['delta']:+.3f} (z={e['delta_z']:+.2f})</td></tr>"
        for e in res.get("top_edge_increases", [])[:5]
    )
    e_dec = "".join(
        f"<tr><td>{_esc(BAND_RU.get(e['band'], e['band']))}</td>"
        f"<td>{_esc(e['roi_a_ru'])} ↔ {_esc(e['roi_b_ru'])}</td>"
        f"<td class='num neg'>{e['delta']:+.3f} (z={e['delta_z']:+.2f})</td></tr>"
        for e in res.get("top_edge_decreases", [])[:5]
    )
    edges_tbl = (
        "<h2>Топ усилений связности (B > A)</h2>"
        "<table class='data'><tr><th>Ритм</th><th>Связь</th><th class='num'>Изменение</th></tr>"
        + e_inc
        + "</table>"
        "<h2>Топ ослаблений связности (B < A)</h2>"
        "<table class='data'><tr><th>Ритм</th><th>Связь</th><th class='num'>Изменение</th></tr>"
        + e_dec
        + "</table>"
    )
    return kpi + callout + idx_tbl + edges_tbl


def _render_compare_all_html(res: dict[str, Any], focus_subject: str = "") -> str:
    s = res["summary"]
    kpi = (
        "<table class='kpi'><tr>"
        f"<td><div class='kpi-title'>Испытуемых / пар</div>"
        f"<div class='kpi-val'>{s['n_subjects']} / {s['n_pairs']}</div>"
        f"<div class='kpi-sub'>Область: {_esc(res['scope'])}</div></td>"
        f"<td><div class='kpi-title'>Медиана сходства графа</div>"
        f"<div class='kpi-val'>r = {s['r_graph']['median']:+.3f}</div>"
        f"<div class='kpi-sub'>IQR [{s['r_graph']['iqr'][0]:+.2f}; {s['r_graph']['iqr'][1]:+.2f}]</div></td>"
        f"<td><div class='kpi-title'>Медиана макро-профиля</div>"
        f"<div class='kpi-val'>cos = {s['cos_macro']['median']:+.3f}</div>"
        f"<div class='kpi-sub'>IQR [{s['cos_macro']['iqr'][0]:+.2f}; {s['cos_macro']['iqr'][1]:+.2f}]</div></td>"
        "</tr></table>"
    )
    callout = f"<div class='callout'><b>Групповая интерпретация:</b><br>{_esc(res.get('narrative', ''))}</div>"

    t_rows = []
    for t in res.get("typicality", []):
        is_f = focus_subject and t["subject"] == focus_subject
        subj_html = f"<b>★ {_esc(t['subject'])}</b>" if is_f else f"<b>{_esc(t['subject'])}</b>"
        prof = _esc(t.get("profile_type", "—"))
        t_rows.append(
            f"<tr><td>{subj_html}</td>"
            f"<td class='num'><b>{t['mean_r_graph']:+.3f}</b></td>"
            f"<td class='num'>{t['mean_cos_macro']:+.3f}</td>"
            f"<td>{_esc(t['nearest_graph'])} ({t['nearest_graph_r']:+.2f})</td>"
            f"<td>{_esc(t['opposite_graph'])} ({t['opposite_graph_r']:+.2f})</td>"
            f"<td>{prof}</td></tr>"
        )
    typ_tbl = (
        "<h2>Типичность испытуемых и ближайшие соседи</h2>"
        "<table class='data'><tr><th>ID</th><th class='num'>Ср. r (граф)</th><th class='num'>Ср. макро</th>"
        "<th>Ближайший</th><th>Наиболее отличный</th><th>Профиль</th></tr>"
        + "".join(t_rows)
        + "</table>"
    )
    sim_mat = _sim_matrix_html(res["subjects"], res["r_graph_matrix"], "Матрица сходства графов (Pearson r)")
    return kpi + callout + typ_tbl + sim_mat


def _render_pair_subjects_html(res: dict[str, Any]) -> str:
    sa, sb = res["subj_a"], res["subj_b"]
    sim = res.get("reaction_similarity") or res.get("similarity") or {}
    meta_list = TRANS_INDEX_META if res["mode"] == "compare_subjects_reaction" else SINGLE_INDEX_META

    kpi = (
        "<table class='kpi'><tr>"
        f"<td><div class='kpi-title'>Сравниваемая пара</div>"
        f"<div class='kpi-val'>{_esc(sa)} vs {_esc(sb)}</div>"
        f"<div class='kpi-sub'>{_esc(res.get('transition') or res.get('cond') or '')}</div></td>"
        f"<td><div class='kpi-title'>Сходство графа (Pearson r)</div>"
        f"<div class='kpi-val'>{float(sim.get('pearson_r', 0.0)):+.3f}</div>"
        f"<div class='kpi-sub'>Косинусное: {float(sim.get('cosine', 0.0)):+.3f}</div></td>"
        "</tr></table>"
    )
    callout = f"<div class='callout'><b>Интерпретация сравнения:</b><br>{_esc(res.get('narrative', ''))}</div>"

    rows = []
    for k, title, fmt in meta_list:
        ic = res["index_comparison"][k]
        rows.append(
            f"<tr><td>{_esc(title)}</td>"
            f"<td class='num'>{fmt.format(ic['subj_a'])}</td>"
            f"<td class='num'>{fmt.format(ic['subj_b'])}</td>"
            f"<td class='num'><b>{fmt.format(ic['diff_b_minus_a'])}</b></td></tr>"
        )
    tbl = (
        "<h2>Сравнение ключевых индексов</h2>"
        f"<table class='data'><tr><th>Индекс</th><th class='num'>{_esc(sa)}</th>"
        f"<th class='num'>{_esc(sb)}</th><th class='num'>Разница ({_esc(sb)} − {_esc(sa)})</th></tr>"
        + "".join(rows)
        + "</table>"
    )
    return kpi + callout + tbl


def build_diagnostics_html(payload: dict[str, Any]) -> str:
    res = payload.get("result") or {}
    mode = str(res.get("mode", ""))
    m_info = payload.get("model_info") or {}
    in_train = payload.get("in_train")
    focus = str(payload.get("focus_subject") or "")

    # Заголовок и метаданные
    title_map = {
        "session_multi": "Комплексный сравнительный отчёт по файлам сессии",
        "single": f"ИИ-диагностика записи: {res.get('label', '')}",
        "compare": f"Анализ перехода: {res.get('name_a', '')} → {res.get('name_b', '')}",
        "compare_subjects_reaction": f"Сравнение реакций: {res.get('subj_a', '')} vs {res.get('subj_b', '')}",
        "compare_subjects_state": f"Сравнение состояния: {res.get('subj_a', '')} vs {res.get('subj_b', '')}",
        "compare_all_subjects": "Групповое попарное сравнение выборки",
        "cohort_bundle": "Сводный анализ всей когорты",
    }
    title = title_map.get(mode, "Отчёт ИИ-диагностики и сравнения")

    badges: list[str] = []
    if in_train is False:
        badges.append("<span class='badge-ok'>Честный out-of-sample тест</span>")
    elif in_train is True:
        badges.append("<span class='badge-warn'>Испытуемый был в обучении (in-sample)</span>")
    if m_info.get("path"):
        nl_s = ", ".join(m_info.get("nl_features") or []) or "нет"
        badges.append(
            f"<span class='badge-info'>Модель: {_esc(Path(str(m_info['path'])).name)} "
            f"({m_info.get('state', '?')}, {m_info.get('band_set', '?')}, Россо: {_esc(nl_s)})</span>"
        )

    if mode == "session_multi":
        body = _render_session_multi_html(res)
    elif mode == "single":
        body = _render_single_html(res)
    elif mode == "compare":
        body = _render_compare_html(res)
    elif mode in ("compare_subjects_reaction", "compare_subjects_state"):
        body = _render_pair_subjects_html(res)
    elif mode == "compare_all_subjects":
        body = _render_compare_all_html(res, focus_subject=focus)
    elif mode == "cohort_bundle":
        coh = res.get("cohort") or {}
        all_s = res.get("all_subjects") or {}
        body = (
            f"<div class='callout'><b>Резюме по когорте:</b><br>{_esc(coh.get('narrative', ''))}</div>"
            + _render_compare_all_html(all_s, focus_subject=focus)
        )
    else:
        body = f"<pre>{_esc(payload.get('report_text', ''))}</pre>"

    glossary = (
        "<div class='glossary'>"
        "<b>Как читать показатели:</b> "
        "<b>dwPLI</b> — фазовая связность между корковыми зонами (устойчива к объёмной проводимости; выше = сильнее синхронизация). "
        "<b>Перцентиль (P0–P100)</b> — положение записи относительно группы нормы (P25–P75 — типичный коридор). "
        "<b>Активность (%)</b> — вероятность того, что паттерн мозга ближе к активной задаче (<i>own/other</i>), чем к покою (<i>fon</i>). "
        "<b>Pearson r</b> — пространственное сходство графов (от −1 противоположные до +1 идентичные)."
        "</div>"
    )

    return (
        "<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>"
        f"<style>{_CSS}</style></head><body>"
        f"<h1>{_esc(title)}</h1>"
        f"<div class='meta'>{' '.join(badges)}</div>"
        f"{body}{glossary}</body></html>"
    )


class DiagnosticsReportDialog(QDialog):
    """Интерактивное окно ИИ-диагностики: понятный HTML-отчёт, технический текст, 3D-карта и экспорт."""

    show_map_requested = Signal()

    def __init__(
        self,
        payload: dict[str, Any],
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._payload = payload
        self._lang = lang
        self._html_report = build_diagnostics_html(payload)
        self.resize(1020, 740)
        self.setWindowTitle(tr("dlg_diag_title", lang))
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        self.browser.setHtml(self._html_report)
        layout.addWidget(self.browser, stretch=1)

        btn_row = QHBoxLayout()

        self.btn_show_3d = QPushButton(tr("btn_diag_show_3d", self._lang))
        self.btn_show_3d.setProperty("accent", "true")
        has_map = self._payload.get("map_3d") is not None
        self.btn_show_3d.setVisible(has_map)
        self.btn_show_3d.clicked.connect(self._on_show_3d_clicked)

        self.btn_save_html = QPushButton(tr("btn_export_html", self._lang))
        self.btn_save_html.setProperty("accent", "true" if not has_map else "false")
        self.btn_save_html.clicked.connect(self._save_html)

        self.btn_save_json = QPushButton(tr("btn_export_json", self._lang))
        self.btn_save_json.clicked.connect(self._save_json)

        self.btn_close = QPushButton(tr("dlg_btn_close", self._lang))
        self.btn_close.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_show_3d)
        btn_row.addWidget(self.btn_save_html)
        btn_row.addWidget(self.btn_save_json)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def _on_show_3d_clicked(self) -> None:
        self.show_map_requested.emit()
        self.accept()

    def _save_html(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить HTML-отчёт", "ai_diagnostics_report.html", "HTML (*.html)"
        )
        if not path:
            return
        try:
            Path(path).write_text(self._html_report, encoding="utf-8")
            QMessageBox.information(self, "Сохранено", f"HTML-отчёт сохранён:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка", str(exc))

    def _save_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт результатов (.json)", "ai_diagnostics_report.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            Path(path).write_text(
                json.dumps(self._payload.get("result", {}), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            QMessageBox.information(self, "Сохранено", f"JSON сохранён:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка", str(exc))