from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.viz.i18n import tr


class StatesTab(QWidget):
    """Вкладка разметки интервалов и статистического сравнения состояний ЗГ / ОГ."""

    interval_selected = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "ru"
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # 1. Разметка ЗГ / ОГ на 2D-графике
        self.gb_seg = QGroupBox()
        s_lay = QVBoxLayout(self.gb_seg)
        s_lay.setSpacing(6)

        form = QFormLayout()
        form.setSpacing(5)

        self.lbl_detect_mode = QLabel()
        self.combo_detect_mode = QComboBox()
        self.combo_detect_mode.addItem("", "auto")
        self.combo_detect_mode.addItem("", "events")
        self.combo_detect_mode.addItem("", "alpha")

        self.lbl_ec_event = QLabel()
        self.combo_ec_event = QComboBox()

        self.lbl_eo_event = QLabel()
        self.combo_eo_event = QComboBox()

        form.addRow(self.lbl_detect_mode, self.combo_detect_mode)
        form.addRow(self.lbl_ec_event, self.combo_ec_event)
        form.addRow(self.lbl_eo_event, self.combo_eo_event)

        btn_row = QHBoxLayout()
        self.btn_detect_states = QPushButton()
        self.btn_detect_states.setEnabled(False)

        self.btn_clear_states = QPushButton()
        self.btn_clear_states.setEnabled(False)

        btn_row.addWidget(self.btn_detect_states, stretch=2)
        btn_row.addWidget(self.btn_clear_states, stretch=1)

        self.table_intervals = QTableWidget(0, 4)
        self.table_intervals.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_intervals.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_intervals.verticalHeader().setVisible(False)
        self.table_intervals.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_intervals.setMaximumHeight(150)
        self.table_intervals.cellClicked.connect(self._on_table_clicked)

        s_lay.addLayout(form)
        s_lay.addLayout(btn_row)
        s_lay.addWidget(self.table_intervals)
        layout.addWidget(self.gb_seg)

        # 2. Единый блок статистического сравнения ЗГ и ОГ
        self.gb_stats = QGroupBox()
        st_lay = QVBoxLayout(self.gb_stats)
        st_lay.setSpacing(6)

        band_form = QFormLayout()
        self.lbl_band = QLabel()
        self.combo_state_band = QComboBox()
        self.combo_state_band.addItem("", (8.0, 13.0))
        self.combo_state_band.addItem("", (4.0, 8.0))
        self.combo_state_band.addItem("", (13.0, 30.0))
        self.combo_state_band.addItem("", (1.0, 40.0))
        band_form.addRow(self.lbl_band, self.combo_state_band)

        self.btn_compare_states = QPushButton()
        self.btn_compare_states.setProperty("accent", "true")
        self.btn_compare_states.setEnabled(False)

        self.btn_toggle_tmap = QPushButton()
        self.btn_toggle_tmap.setCheckable(True)
        self.btn_toggle_tmap.setEnabled(False)

        self.lbl_state_summary = QLabel()
        self.lbl_state_summary.setWordWrap(True)

        st_lay.addLayout(band_form)
        st_lay.addWidget(self.btn_compare_states)
        st_lay.addWidget(self.btn_toggle_tmap)
        st_lay.addWidget(self.lbl_state_summary)
        layout.addWidget(self.gb_stats)

        layout.addStretch(1)
        self.retranslate("ru")

    def populate_intervals_table(
        self,
        ec_intervals: list[tuple[float, float]],
        eo_intervals: list[tuple[float, float]],
    ) -> None:
        rows: list[tuple[str, float, float]] = []
        for t0, t1 in ec_intervals:
            rows.append(("EC", t0, t1))
        for t0, t1 in eo_intervals:
            rows.append(("EO", t0, t1))
        rows.sort(key=lambda r: r[1])

        self.table_intervals.setRowCount(len(rows))
        for r_idx, (code, t0, t1) in enumerate(rows):
            label = tr("state_ec_short" if code == "EC" else "state_eo_short", self._lang)
            color = QColor("#1d4ed8") if code == "EC" else QColor("#047857")

            it_state = QTableWidgetItem(label)
            it_state.setForeground(color)
            it_state.setData(Qt.ItemDataRole.UserRole, (t0, t1))

            it_start = QTableWidgetItem(f"{t0:.1f}")
            it_end = QTableWidgetItem(f"{t1:.1f}")
            it_dur = QTableWidgetItem(f"{(t1 - t0):.1f}")

            self.table_intervals.setItem(r_idx, 0, it_state)
            self.table_intervals.setItem(r_idx, 1, it_start)
            self.table_intervals.setItem(r_idx, 2, it_end)
            self.table_intervals.setItem(r_idx, 3, it_dur)

    def _on_table_clicked(self, row: int, _col: int) -> None:
        item = self.table_intervals.item(row, 0)
        if item is None:
            return
        bounds = item.data(Qt.ItemDataRole.UserRole)
        if bounds is not None:
            self.interval_selected.emit(float(bounds[0]), float(bounds[1]))

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.gb_seg.setTitle(tr("grp_segmentation", lang))
        self.lbl_detect_mode.setText(tr("lbl_detect_mode", lang))
        self.combo_detect_mode.setItemText(0, tr("mode_auto", lang))
        self.combo_detect_mode.setItemText(1, tr("mode_events", lang))
        self.combo_detect_mode.setItemText(2, tr("mode_alpha", lang))
        self.lbl_ec_event.setText(tr("lbl_ec_event", lang))
        self.lbl_eo_event.setText(tr("lbl_eo_event", lang))
        self.btn_detect_states.setText(tr("btn_detect_states", lang))
        self.btn_clear_states.setText(tr("btn_clear_states", lang))

        self.table_intervals.setHorizontalHeaderLabels(
            [
                tr("col_state", lang),
                tr("col_start", lang),
                tr("col_end", lang),
                tr("col_dur", lang),
            ]
        )

        self.gb_stats.setTitle(tr("grp_stats", lang))
        self.lbl_band.setText(tr("lbl_band", lang))
        self.combo_state_band.setItemText(0, tr("band_alpha", lang))
        self.combo_state_band.setItemText(1, tr("band_theta", lang))
        self.combo_state_band.setItemText(2, tr("band_beta", lang))
        self.combo_state_band.setItemText(3, tr("band_full", lang))
        self.btn_compare_states.setText(tr("btn_compare", lang))
        self.btn_toggle_tmap.setText(tr("btn_tmap", lang))
        if not self.lbl_state_summary.text():
            self.lbl_state_summary.setText(tr("state_hint_empty", lang))
