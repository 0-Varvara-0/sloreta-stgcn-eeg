from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from src.viz.i18n import tr, translate_roi_name


class StateComparisonDialog(QDialog):
    """Отдельное окно подробных результатов статистического сравнения ЗГ и ОГ."""

    roi_selected = Signal(int)
    show_tmap_requested = Signal()

    def __init__(
        self,
        result: dict[str, Any],
        roi_names: list[str],
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._result = result
        self._roi_names = roi_names
        self._lang = lang
        self.resize(860, 560)
        self.setWindowTitle(tr("dlg_report_title", lang))
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Сводка интегральных метрик
        gb_summary = QGroupBox(self._result.get("band_label", ""))
        s_lay = QVBoxLayout(gb_summary)

        algo = str(self._result.get("algorithm", "power"))
        is_power = algo == "power"
        acc = self._result.get("cv_accuracy")
        acc_str = f"{acc:.1f}%" if acc is not None else "n/a"
        n_sig = self._result.get("n_significant_fdr", 0)
        n_ec = self._result.get("n_windows_ec", 0)
        n_eo = self._result.get("n_windows_eo", 0)
        ent_ec = self._result.get("entropy_ec_mean", 0.0)
        ent_eo = self._result.get("entropy_eo_mean", 0.0)
        m_ec = self._result.get("metric_ec_mean", ent_ec)
        m_eo = self._result.get("metric_eo_mean", ent_eo)

        if self._lang == "en":
            metric_line = (
                f"<b>Shannon Entropy (EC → EO):</b> {ent_ec:.3f} → {ent_eo:.3f}"
                if is_power
                else f"<b>Mean Metric (EC → EO):</b> {m_ec:.4f} → {m_eo:.4f}"
            )
            summary_html = (
                f"<b>Analyzed Windows:</b> EC = {n_ec}, EO = {n_eo}  |  "
                f"<b>Significant Cortical Zones (FDR < 0.05):</b> {n_sig} / 68<br>"
                f"{metric_line}  |  <b>Cross-Validation Accuracy:</b> {acc_str}"
            )
        else:
            metric_line = (
                f"<b>Спектральная энтропия (ЗГ → ОГ):</b> {ent_ec:.3f} → {ent_eo:.3f}"
                if is_power
                else f"<b>Среднее метрики (ЗГ → ОГ):</b> {m_ec:.4f} → {m_eo:.4f}"
            )
            summary_html = (
                f"<b>Окна анализа:</b> ЗГ = {n_ec}, ОГ = {n_eo}  |  "
                f"<b>Достоверные зоны коры (FDR < 0.05):</b> {n_sig} из 68<br>"
                f"{metric_line}  |  <b>Точность кросс-валидации (CV):</b> {acc_str}"
            )

        lbl_metrics = QLabel(summary_html)
        lbl_metrics.setWordWrap(True)
        s_lay.addWidget(lbl_metrics)
        layout.addWidget(gb_summary)

        # Полная таблица всех 68 зон коры
        self.table = QTableWidget(0, 5)
        col5_key = "dlg_col_supp" if is_power else "dlg_col_diff"
        self.table.setHorizontalHeaderLabels(
            [
                tr("dlg_col_roi", self._lang),
                tr("dlg_col_t", self._lang),
                tr("dlg_col_p", self._lang),
                tr("dlg_col_fdr", self._lang),
                tr(col5_key, self._lang),
            ]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)

        self.table.cellClicked.connect(self._on_row_clicked)
        self._populate_table()
        layout.addWidget(self.table, stretch=1)

        # Кнопки внизу окна
        btn_row = QHBoxLayout()
        self.btn_tmap = QPushButton(tr("dlg_btn_tmap", self._lang))
        self.btn_tmap.setProperty("accent", "true")
        self.btn_tmap.clicked.connect(self._on_tmap_clicked)

        self.btn_close = QPushButton(tr("dlg_btn_close", self._lang))
        self.btn_close.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_tmap)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def _populate_table(self) -> None:
        t_vals = np.asarray(self._result["t_values"], dtype=np.float64)
        p_vals = np.asarray(self._result["p_values"], dtype=np.float64)
        p_fdr = np.asarray(self._result["p_fdr"], dtype=np.float64)
        supp = np.asarray(self._result["suppression_pct"], dtype=np.float64)

        is_power = str(self._result.get("algorithm", "power")) == "power"
        order = np.argsort(t_vals)[::-1] if is_power else np.argsort(np.abs(t_vals))[::-1]
        self.table.setRowCount(len(order))

        bold_font = QFont()
        bold_font.setBold(True)

        for row_idx, roi_idx in enumerate(order):
            raw_name = self._roi_names[roi_idx] if roi_idx < len(self._roi_names) else f"ROI {roi_idx + 1}"
            loc_name = translate_roi_name(raw_name, lang=self._lang, include_raw=False)

            is_sig = p_fdr[roi_idx] < 0.05

            it_name = QTableWidgetItem(loc_name)
            it_name.setData(Qt.ItemDataRole.UserRole, int(roi_idx))

            it_t = QTableWidgetItem(f"{t_vals[roi_idx]:+.2f}")
            it_t.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            it_p = QTableWidgetItem(f"{p_vals[roi_idx]:.4g}")
            it_p.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            it_fdr = QTableWidgetItem(f"{p_fdr[roi_idx]:.4g}")
            it_fdr.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            it_supp = QTableWidgetItem(f"{supp[roi_idx]:+.1f}%")
            it_supp.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            if is_sig:
                for it in (it_name, it_t, it_fdr, it_supp):
                    it.setFont(bold_font)
                    it.setForeground(QColor("#0284c7"))

            self.table.setItem(row_idx, 0, it_name)
            self.table.setItem(row_idx, 1, it_t)
            self.table.setItem(row_idx, 2, it_p)
            self.table.setItem(row_idx, 3, it_fdr)
            self.table.setItem(row_idx, 4, it_supp)

    def _on_row_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item is not None:
            roi_idx = item.data(Qt.ItemDataRole.UserRole)
            if roi_idx is not None:
                self.roi_selected.emit(int(roi_idx))

    def _on_tmap_clicked(self) -> None:
        self.show_tmap_requested.emit()
        self.accept()