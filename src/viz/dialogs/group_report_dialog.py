from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.viz.i18n import tr


class GroupComparisonDialog(QDialog):
    """Окно группового парного сравнения ЗГ и ОГ по выбранным записям сессии."""

    roi_selected = Signal(int)
    show_tmap_requested = Signal()

    def __init__(
        self,
        result: dict[str, Any],
        lang: str = "ru",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._result = result
        self._lang = lang
        self.setWindowTitle(tr("dlg_group_title", lang))
        self.resize(960, 740)
        self._build_ui()
        self._render_chart()
        self._populate_tables()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        n_rec = int(self._result["n_recordings"])
        n_sig = int(self._result["n_significant_fdr"])
        band = str(self._result["band_label"])
        mean_supp = float(self._result["mean_suppression_global"])
        mean_dz = float(self._result["mean_dz_global"])
        ent_ec = float(self._result["entropy_ec_mean"])
        ent_eo = float(self._result["entropy_eo_mean"])
        skipped = list(self._result.get("skipped") or [])

        if self._lang == "en":
            summary_html = (
                f"<b>Group Paired EC vs EO Comparison — {band}</b> (N = {n_rec} recordings)<br>"
                f"Significant cortical zones (<b>FDR &lt; 0.05</b>): <b>{n_sig} / 68</b>  |  "
                f"Mean power change: <b>{mean_supp:+.1f}%</b>  |  "
                f"Mean Cohen's d<sub>z</sub>: <b>{mean_dz:+.2f}</b><br>"
                f"Mean spectral entropy (EC → EO): <b>{ent_ec:.3f} → {ent_eo:.3f}</b>"
            )
        else:
            summary_html = (
                f"<b>Групповое парное сравнение ЗГ и ОГ — {band}</b> (записей N = {n_rec})<br>"
                f"Достоверных корковых зон (<b>FDR &lt; 0.05</b>): <b>{n_sig} из 68</b>  |  "
                f"Среднее подавление: <b>{mean_supp:+.1f}%</b>  |  "
                f"Средний Cohen's d<sub>z</sub>: <b>{mean_dz:+.2f}</b><br>"
                f"Средняя спектральная энтропия (ЗГ → ОГ): <b>{ent_ec:.3f} → {ent_eo:.3f}</b>"
            )
        if skipped:
            summary_html += f"<br><i>Пропущены: {', '.join(skipped)}</i>"

        lbl_summary = QLabel(summary_html)
        lbl_summary.setWordWrap(True)
        lbl_summary.setTextFormat(Qt.TextFormat.RichText)
        lbl_summary.setStyleSheet(
            "padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 6px;"
        )
        layout.addWidget(lbl_summary)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setMinimumHeight(210)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        layout.addWidget(self.plot_widget, stretch=3)

        self.tabs = QTabWidget()

        # Вкладка 1: 68 корковых зон
        self.table_rois = QTableWidget(0, 7)
        self.table_rois.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_rois.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_rois.verticalHeader().setVisible(False)
        self.table_rois.setHorizontalHeaderLabels(
            [
                tr("dlg_col_roi", self._lang),
                "t (paired)" if self._lang == "en" else "t (парный)",
                "p-value",
                "q (FDR)",
                "Cohen's d_z",
                tr("dlg_col_supp", self._lang),
                "EC > EO" if self._lang == "en" else "ЗГ > ОГ",
            ]
        )
        hdr1 = self.table_rois.horizontalHeader()
        hdr1.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 7):
            hdr1.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table_rois.cellClicked.connect(self._on_roi_row_clicked)

        # Вкладка 2: Сводка по записям
        self.table_recs = QTableWidget(0, 6)
        self.table_recs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_recs.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_recs.verticalHeader().setVisible(False)
        self.table_recs.setHorizontalHeaderLabels(
            [
                "Recording" if self._lang == "en" else "Запись",
                "EC / EO, s" if self._lang == "en" else "ЗГ / ОГ, с",
                "EC, dB" if self._lang == "en" else "ЗГ, дБ",
                "EO, dB" if self._lang == "en" else "ОГ, дБ",
                "Power Change, %" if self._lang == "en" else "Изменение, %",
                "ROIs EC>EO" if self._lang == "en" else "Зон ЗГ>ОГ",
            ]
        )
        hdr2 = self.table_recs.horizontalHeader()
        hdr2.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 6):
            hdr2.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)

        self.tabs.addTab(
            self.table_rois,
            "Cortical Zones (68)" if self._lang == "en" else "Корковые зоны (68)",
        )
        self.tabs.addTab(
            self.table_recs,
            "Recordings Summary" if self._lang == "en" else "Сводка по записям",
        )
        layout.addWidget(self.tabs, stretch=4)

        btn_row = QHBoxLayout()
        self.btn_tmap = QPushButton(tr("dlg_group_btn_tmap", self._lang))
        self.btn_tmap.setProperty("accent", "true")
        self.btn_tmap.clicked.connect(self._on_tmap_clicked)

        self.btn_export = QPushButton("Export .csv" if self._lang == "en" else "Экспорт .csv")
        self.btn_export.clicked.connect(self._on_export_csv)

        self.btn_close = QPushButton(tr("dlg_btn_close", self._lang))
        self.btn_close.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_tmap)
        btn_row.addWidget(self.btn_export)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def _render_chart(self) -> None:
        self.plot_widget.clear()
        recs = list(self._result.get("per_recording", []))
        if not recs:
            return
        xs = np.arange(len(recs), dtype=np.float64)
        vals = [float(r["suppression_pct"]) for r in recs]
        labels = [str(r["name"])[:18] for r in recs]
        brushes = [pg.mkBrush("#0284c7" if v >= 0.0 else "#dc2626") for v in vals]
        bars = pg.BarGraphItem(x=xs, height=vals, width=0.58, brushes=brushes)
        self.plot_widget.addItem(bars)
        self.plot_widget.addLine(y=0.0, pen=pg.mkPen("#64748b", width=1.2))
        mean_v = float(np.mean(vals))
        self.plot_widget.addLine(
            y=mean_v,
            pen=pg.mkPen("#059669", width=1.8, style=Qt.PenStyle.DashLine),
        )
        self.plot_widget.getAxis("bottom").setTicks([list(zip(xs, labels))])
        self.plot_widget.setLabel(
            "left", "Power Change EC→EO (%)" if self._lang == "en" else "Подавление ЗГ→ОГ (%)"
        )
        self.plot_widget.setTitle(
            f"Среднее изменение мощности по записям (пунктир = среднее по группе {mean_v:+.1f}%)"
            if self._lang == "ru"
            else f"Per-recording power change (dashed = group mean {mean_v:+.1f}%)"
        )

    def _populate_tables(self) -> None:
        n_rec = int(self._result["n_recordings"])
        roi_rows = list(self._result.get("roi_rows", []))
        self.table_rois.setRowCount(len(roi_rows))

        bold = QFont()
        bold.setBold(True)

        for r_idx, row in enumerate(roi_rows):
            is_sig = float(row["p_fdr"]) < 0.05
            it_name = QTableWidgetItem(str(row["loc_name"]))
            it_name.setData(Qt.ItemDataRole.UserRole, int(row["roi_idx"]))
            it_t = QTableWidgetItem(f"{float(row['t_stat']):+.2f}")
            it_p = QTableWidgetItem(f"{float(row['p_val']):.4g}")
            it_fdr = QTableWidgetItem(f"{float(row['p_fdr']):.4g}")
            it_dz = QTableWidgetItem(f"{float(row['cohens_dz']):+.2f}")
            it_supp = QTableWidgetItem(f"{float(row['suppression_pct']):+.1f}%")
            it_cnt = QTableWidgetItem(f"{int(row['n_pos_subjects'])}/{n_rec}")

            for it in (it_t, it_p, it_fdr, it_dz, it_supp, it_cnt):
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if is_sig:
                for it in (it_name, it_t, it_fdr, it_dz, it_supp):
                    it.setFont(bold)
                    it.setForeground(QColor("#0284c7"))

            self.table_rois.setItem(r_idx, 0, it_name)
            self.table_rois.setItem(r_idx, 1, it_t)
            self.table_rois.setItem(r_idx, 2, it_p)
            self.table_rois.setItem(r_idx, 3, it_fdr)
            self.table_rois.setItem(r_idx, 4, it_dz)
            self.table_rois.setItem(r_idx, 5, it_supp)
            self.table_rois.setItem(r_idx, 6, it_cnt)

        recs = list(self._result.get("per_recording", []))
        self.table_recs.setRowCount(len(recs))
        for r_idx, r in enumerate(recs):
            it_n = QTableWidgetItem(str(r["name"]))
            it_dur = QTableWidgetItem(f"{r['ec_sec']:.1f} / {r['eo_sec']:.1f}")
            it_ec = QTableWidgetItem(f"{r['mean_ec_db']:.1f}")
            it_eo = QTableWidgetItem(f"{r['mean_eo_db']:.1f}")
            it_sp = QTableWidgetItem(f"{r['suppression_pct']:+.1f}%")
            it_z = QTableWidgetItem(f"{r['n_rois_ec_gt_eo']}/68")
            for it in (it_dur, it_ec, it_eo, it_sp, it_z):
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table_recs.setItem(r_idx, 0, it_n)
            self.table_recs.setItem(r_idx, 1, it_dur)
            self.table_recs.setItem(r_idx, 2, it_ec)
            self.table_recs.setItem(r_idx, 3, it_eo)
            self.table_recs.setItem(r_idx, 4, it_sp)
            self.table_recs.setItem(r_idx, 5, it_z)

    def _on_roi_row_clicked(self, row_idx: int, _col: int) -> None:
        item = self.table_rois.item(row_idx, 0)
        if item is not None:
            roi_idx = item.data(Qt.ItemDataRole.UserRole)
            if roi_idx is not None:
                self.roi_selected.emit(int(roi_idx))

    def _on_tmap_clicked(self) -> None:
        self.show_tmap_requested.emit()
        self.accept()

    def _on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить групповой отчёт CSV",
            "group_ec_eo_comparison.csv",
            "CSV (*.csv)",
        )
        if not path:
            return
        with open(Path(path), "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(
                ["roi_idx", "raw_name", "name", "t_stat", "p_val", "p_fdr", "cohens_dz", "diff_db", "suppression_pct", "n_pos"]
            )
            for row in self._result.get("roi_rows", []):
                writer.writerow(
                    [
                        row["roi_idx"],
                        row["raw_name"],
                        row["loc_name"],
                        row["t_stat"],
                        row["p_val"],
                        row["p_fdr"],
                        row["cohens_dz"],
                        row["diff_db"],
                        row["suppression_pct"],
                        row["n_pos_subjects"],
                    ]
                )