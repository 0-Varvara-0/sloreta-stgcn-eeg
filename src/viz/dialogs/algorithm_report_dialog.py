from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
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
    QVBoxLayout,
    QWidget,
)


class AlgorithmReportDialog(QDialog):
    """Окно самостоятельного результата одного из 7 алгоритмов (график + 68 зон + 3D-карта)."""

    roi_selected = Signal(int)
    show_map_requested = Signal()

    def __init__(
        self,
        result: dict[str, Any],
        lang: str = "ru",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._result = result
        self._lang = lang
        self._hc_highlight_scatter: pg.ScatterPlotItem | None = None
        self.setWindowTitle(str(result.get("algo_label", "Результат алгоритма")))
        self.resize(920, 720)
        self._build_ui()
        self._render_chart()
        self._populate_table()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.lbl_summary = QLabel(str(self._result.get("summary_html", "")))
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_summary.setStyleSheet(
            "padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 6px;"
        )
        layout.addWidget(self.lbl_summary)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setMinimumHeight(250)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        layout.addWidget(self.plot_widget, stretch=3)

        self.table = QTableWidget(0, 5)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalHeaderLabels(
            [
                "#",
                "Зона коры (Desikan–Killiany)" if self._lang == "ru" else "Cortical ROI",
                str(self._result.get("value_col_title", "Значение")),
                "± SD",
                str(self._result.get("extra_col_title", "Дополнительно")),
            ]
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.cellClicked.connect(self._on_row_clicked)
        layout.addWidget(self.table, stretch=4)

        btn_row = QHBoxLayout()
        self.btn_show_3d = QPushButton(
            "Показать карту алгоритма в 3D" if self._lang == "ru" else "Show Algorithm Map in 3D"
        )
        self.btn_show_3d.setProperty("accent", "true")
        self.btn_show_3d.clicked.connect(self._on_show_3d_clicked)

        self.btn_export_csv = QPushButton("Экспорт .csv" if self._lang == "ru" else "Export .csv")
        self.btn_export_csv.clicked.connect(self._on_export_csv)

        self.btn_close = QPushButton("Закрыть" if self._lang == "ru" else "Close")
        self.btn_close.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_show_3d)
        btn_row.addWidget(self.btn_export_csv)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def _render_chart(self) -> None:
        self.plot_widget.clear()
        chart_type = str(self._result.get("chart_type", ""))
        data = self._result.get("chart_data", {})

        if chart_type == "bands":
            labels: list[str] = list(data.get("labels", []))
            rel_pct: list[float] = list(data.get("rel_pct", []))
            sel_idx = int(data.get("selected_idx", -1))
            xs = np.arange(len(labels), dtype=np.float64)
            brushes = [
                pg.mkBrush("#0284c7" if i == sel_idx else "#94a3b8")
                for i in range(len(labels))
            ]
            bars = pg.BarGraphItem(x=xs, height=rel_pct, width=0.62, brushes=brushes)
            self.plot_widget.addItem(bars)
            self.plot_widget.getAxis("bottom").setTicks([list(zip(xs, labels))])
            self.plot_widget.setLabel("left", "Относительная мощность (%)")
            self.plot_widget.setTitle("Спектральный профиль по 7 каноническим ритмам (выделен выбранный)")

        elif chart_type == "scales":
            labels = list(data.get("labels", []))
            rel_pct = list(data.get("rel_pct", []))
            dom_idx = int(data.get("dominant_idx", -1))
            xs = np.arange(len(labels), dtype=np.float64)
            brushes = [
                pg.mkBrush("#059669" if i == dom_idx else "#64748b")
                for i in range(len(labels))
            ]
            bars = pg.BarGraphItem(x=xs, height=rel_pct, width=0.62, brushes=brushes)
            self.plot_widget.addItem(bars)
            self.plot_widget.getAxis("bottom").setTicks([list(zip(xs, labels))])
            self.plot_widget.setLabel("left", "Доля вейвлет-энергии (%)")
            self.plot_widget.setTitle("Распределение относительной энергии по вейвлет-масштабам Россо")

        elif chart_type == "hc_plane":
            bounds = data.get("bounds", {})
            h_min = bounds.get("h_min", [])
            c_min = bounds.get("c_min", [])
            h_max = bounds.get("h_max", [])
            c_max = bounds.get("c_max", [])
            pen_bound = pg.mkPen("#64748b", width=1.6, style=Qt.PenStyle.DashLine)
            self.plot_widget.plot(h_min, c_min, pen=pen_bound, name="C_min / C_max")
            self.plot_widget.plot(h_max, c_max, pen=pen_bound)

            h_vals = np.asarray(data.get("h_pe", []), dtype=np.float64)
            c_vals = np.asarray(data.get("c_mpr", []), dtype=np.float64)
            hemis = list(data.get("hemispheres", []))
            brushes = [pg.mkBrush("#2563eb" if h == "lh" else "#059669") for h in hemis]
            scatter = pg.ScatterPlotItem(
                x=h_vals,
                y=c_vals,
                size=9,
                brush=brushes,
                pen=pg.mkPen("#ffffff", width=0.8),
            )
            self.plot_widget.addItem(scatter)

            self._hc_highlight_scatter = pg.ScatterPlotItem(
                size=16,
                brush=pg.mkBrush(245, 158, 11, 210),
                pen=pg.mkPen("#b45309", width=2.0),
            )
            self.plot_widget.addItem(self._hc_highlight_scatter)

            self.plot_widget.setXRange(0.0, 1.02)
            self.plot_widget.setYRange(0.0, max(0.45, float(np.max(c_max)) * 1.08 if c_max else 0.45))
            self.plot_widget.setLabel("bottom", "Перестановочная энтропия H_PE [0..1]")
            self.plot_widget.setLabel("left", "Статистическая сложность C_MPR [0..1]")
            self.plot_widget.setTitle(
                "Плоскость Россо (H_PE, C_MPR): 68 зон коры (синие = ЛП, зелёные = ПП)"
            )

        elif chart_type == "hist":
            vals = np.asarray(data.get("values", []), dtype=np.float64)
            hist, edges = np.histogram(vals, bins=14)
            centers = 0.5 * (edges[:-1] + edges[1:])
            width = float(edges[1] - edges[0]) * 0.85 if len(edges) > 1 else 0.05
            bars = pg.BarGraphItem(x=centers, height=hist, width=width, brush=pg.mkBrush("#0284c7"))
            self.plot_widget.addItem(bars)
            mean_v = float(data.get("mean", np.mean(vals)))
            self.plot_widget.addLine(x=mean_v, pen=pg.mkPen("#dc2626", width=2.0))
            self.plot_widget.setLabel("bottom", str(data.get("x_label", "Значение")))
            self.plot_widget.setLabel("left", "Число зон коры")
            self.plot_widget.setTitle(f"Распределение по 68 зонам (красная линия = среднее {mean_v:.3f})")

    def _populate_table(self) -> None:
        rows: list[dict[str, Any]] = list(self._result.get("rows", []))
        unit = str(self._result.get("unit", ""))
        self.table.setRowCount(len(rows))
        for r_idx, row in enumerate(rows):
            it_rank = QTableWidgetItem(str(r_idx + 1))
            it_rank.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it_rank.setData(Qt.ItemDataRole.UserRole, int(row["roi_idx"]))

            it_name = QTableWidgetItem(str(row["loc_name"]))
            val_fmt = f"{float(row['value']):.1f}{unit}" if unit == "%" else f"{float(row['value']):.4f}"
            std_fmt = f"±{float(row['std']):.1f}" if unit == "%" else f"±{float(row['std']):.4f}"

            it_val = QTableWidgetItem(val_fmt)
            it_val.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            it_std = QTableWidgetItem(std_fmt)
            it_std.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            it_extra = QTableWidgetItem(str(row.get("extra", "")))

            self.table.setItem(r_idx, 0, it_rank)
            self.table.setItem(r_idx, 1, it_name)
            self.table.setItem(r_idx, 2, it_val)
            self.table.setItem(r_idx, 3, it_std)
            self.table.setItem(r_idx, 4, it_extra)

    def _on_row_clicked(self, row_idx: int, _col: int) -> None:
        item = self.table.item(row_idx, 0)
        if item is None:
            return
        roi_idx = int(item.data(Qt.ItemDataRole.UserRole))
        self.roi_selected.emit(roi_idx)

        if self._hc_highlight_scatter is not None:
            data = self._result.get("chart_data", {})
            h_vals = data.get("h_pe", [])
            c_vals = data.get("c_mpr", [])
            if 0 <= roi_idx < len(h_vals):
                self._hc_highlight_scatter.setData(x=[float(h_vals[roi_idx])], y=[float(c_vals[roi_idx])])

    def _on_show_3d_clicked(self) -> None:
        self.show_map_requested.emit()
        self.accept()

    def _on_export_csv(self) -> None:
        algo = str(self._result.get("algorithm", "algorithm"))
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить таблицу CSV",
            f"result_{algo}.csv",
            "CSV (*.csv)",
        )
        if not path:
            return
        rows = self._result.get("rows", [])
        with open(Path(path), "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["rank", "roi_idx", "raw_name", "name", "value", "std", "extra"])
            for idx, r in enumerate(rows, 1):
                writer.writerow(
                    [idx, r["roi_idx"], r["raw_name"], r["loc_name"], r["value"], r["std"], r.get("extra", "")]
                )