from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.analysis.state_comparison import STATE_ALGORITHMS
from src.viz.i18n import tr

_BAND_SPECS: list[tuple[str, tuple[float, float]]] = [
    ("band_delta", (1.0, 4.0)),
    ("band_theta", (4.0, 8.0)),
    ("band_alpha", (8.0, 13.0)),
    ("band_beta1", (13.0, 17.0)),
    ("band_beta2", (17.0, 21.0)),
    ("band_beta3", (21.0, 25.0)),
    ("band_beta4", (25.0, 29.0)),
]


class StatesTab(QWidget):
    """Вкладка разметки ЗГ/ОГ, 7 алгоритмов анализа и независимого t-сравнения ЗГ/ОГ."""

    interval_selected = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "ru"
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)
        scroll.setWidget(container)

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
        self.table_intervals.setMaximumHeight(135)
        self.table_intervals.cellClicked.connect(self._on_table_clicked)

        s_lay.addLayout(form)
        s_lay.addLayout(btn_row)
        s_lay.addWidget(self.table_intervals)
        layout.addWidget(self.gb_seg)

        # 2. Алгоритмы анализа записи (спектр и Россо)
        self.gb_algo = QGroupBox()
        algo_lay = QVBoxLayout(self.gb_algo)
        algo_lay.setSpacing(6)

        algo_form = QFormLayout()
        algo_form.setSpacing(5)

        self.lbl_algorithm = QLabel()
        self.combo_algorithm = QComboBox()
        for spec in STATE_ALGORITHMS:
            self.combo_algorithm.addItem(spec["label_ru"], spec["id"])
        self.combo_algorithm.currentIndexChanged.connect(self._on_algorithm_changed)

        self.lbl_band = QLabel()
        self.combo_state_band = QComboBox()
        for _key, bounds in _BAND_SPECS:
            self.combo_state_band.addItem("", bounds)
        self.combo_state_band.setCurrentIndex(2)  # Альфа (8–13 Гц)

        self.lbl_algo_segment = QLabel()
        self.combo_algo_segment = QComboBox()
        self.combo_algo_segment.addItem("", "all")
        self.combo_algo_segment.addItem("", "ec")
        self.combo_algo_segment.addItem("", "eo")

        algo_form.addRow(self.lbl_algorithm, self.combo_algorithm)
        algo_form.addRow(self.lbl_band, self.combo_state_band)
        algo_form.addRow(self.lbl_algo_segment, self.combo_algo_segment)

        self.btn_run_algorithm = QPushButton()
        self.btn_run_algorithm.setProperty("accent", "true")
        self.btn_run_algorithm.setEnabled(False)
        self.btn_run_algorithm.setToolTip("Сначала рассчитайте sLORETA (68 зон) или загрузите .npy")

        self.lbl_algo_summary = QLabel()
        self.lbl_algo_summary.setWordWrap(True)

        algo_lay.addLayout(algo_form)
        algo_lay.addWidget(self.btn_run_algorithm)
        algo_lay.addWidget(self.lbl_algo_summary)
        layout.addWidget(self.gb_algo)

        # 3. Независимый блок внизу: сравнение ЗГ и ОГ (классический t-тест, FDR)
        self.gb_compare = QGroupBox()
        cmp_lay = QVBoxLayout(self.gb_compare)
        cmp_lay.setSpacing(6)

        cmp_form = QFormLayout()
        cmp_form.setSpacing(5)
        self.lbl_compare_band = QLabel()
        self.combo_compare_band = QComboBox()
        for _key, bounds in _BAND_SPECS:
            self.combo_compare_band.addItem("", bounds)
        self.combo_compare_band.setCurrentIndex(2)  # Альфа (8–13 Гц)
        cmp_form.addRow(self.lbl_compare_band, self.combo_compare_band)

        self.btn_compare_states = QPushButton()
        self.btn_compare_states.setProperty("accent", "true")
        self.btn_compare_states.setEnabled(False)

        self.lbl_state_summary = QLabel()
        self.lbl_state_summary.setWordWrap(True)

        cmp_lay.addLayout(cmp_form)
        cmp_lay.addWidget(self.btn_compare_states)
        cmp_lay.addWidget(self.lbl_state_summary)
        layout.addWidget(self.gb_compare)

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

        # Блок 7 алгоритмов анализа
        self.gb_algo.setTitle(
            "Analysis Algorithms (Spectrum & Rosso)" if lang == "en" else "Алгоритмы анализа (спектр и Россо)"
        )
        self.lbl_algorithm.setText(tr("lbl_algorithm", lang))
        lbl_key = "label_en" if lang == "en" else "label_ru"
        for idx, spec in enumerate(STATE_ALGORITHMS):
            self.combo_algorithm.setItemText(idx, str(spec[lbl_key]))
        self.lbl_band.setText(tr("lbl_band", lang))
        for idx, (key, _bounds) in enumerate(_BAND_SPECS):
            self.combo_state_band.setItemText(idx, tr(key, lang))
        self.lbl_algo_segment.setText("Segment:" if lang == "en" else "Сегмент расчёта:")
        self.combo_algo_segment.setItemText(0, tr("seg_all", lang))
        self.combo_algo_segment.setItemText(1, tr("seg_ec", lang))
        self.combo_algo_segment.setItemText(2, tr("seg_eo", lang))
        self.btn_run_algorithm.setText(
            "Run Algorithm (Report + 3D)" if lang == "en" else "Рассчитать алгоритм (отчёт + 3D)"
        )

        # Независимый блок t-сравнения ЗГ и ОГ внизу
        self.gb_compare.setTitle(
            "EC vs EO Comparison (t-test, FDR)" if lang == "en" else "Сравнение ЗГ и ОГ (t-тест, FDR)"
        )
        self.lbl_compare_band.setText(tr("lbl_band", lang))
        for idx, (key, _bounds) in enumerate(_BAND_SPECS):
            self.combo_compare_band.setItemText(idx, tr(key, lang))
        self.btn_compare_states.setText(tr("btn_compare", lang))
        if not self.lbl_state_summary.text():
            self.lbl_state_summary.setText(tr("state_hint_empty", lang))

        self._on_algorithm_changed()

    def _on_algorithm_changed(self) -> None:
        algo_id = str(self.combo_algorithm.currentData() or "power")
        spec = next((a for a in STATE_ALGORITHMS if a["id"] == algo_id), STATE_ALGORITHMS[0])
        needs_band = bool(spec.get("needs_band", True))
        self.lbl_band.setEnabled(needs_band)
        self.combo_state_band.setEnabled(needs_band)