from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.viz.i18n import tr

_GRAPH_BANDS: list[tuple[str, str]] = [
    ("delta", "band_delta"),
    ("theta", "band_theta"),
    ("alpha", "band_alpha"),
    ("beta1", "band_beta1"),
    ("beta2", "band_beta2"),
    ("beta3", "band_beta3"),
    ("beta4", "band_beta4"),
]


class GraphsTab(QWidget):
    """Вкладка построения статических и динамических графов связности (dwPLI / |imCoh|) и сборки .npz."""

    edge_selected = Signal(int, int)
    top_edges_changed = Signal(int)
    dynamic_sync_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "ru"
        self._has_dynamic: bool = False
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

        # 1. Параметры графа текущей записи
        self.gb_params = QGroupBox()
        p_lay = QVBoxLayout(self.gb_params)
        p_lay.setSpacing(6)

        form = QFormLayout()
        form.setSpacing(5)

        self.lbl_measure = QLabel()
        self.combo_measure = QComboBox()
        self.combo_measure.addItem("dwPLI (debiased WPLI²)", "dwpli")
        self.combo_measure.addItem("|imCoh| (мнимая когерентность)", "imcoh")

        self.lbl_band = QLabel()
        self.combo_band = QComboBox()
        for band_id, _tr_key in _GRAPH_BANDS:
            self.combo_band.addItem("", band_id)
        self.combo_band.setCurrentIndex(2)  # Альфа по умолчанию

        self.lbl_segment = QLabel()
        self.combo_segment = QComboBox()
        self.combo_segment.addItem("", "all")
        self.combo_segment.addItem("", "ec")
        self.combo_segment.addItem("", "eo")

        self.lbl_density = QLabel()
        self.spin_density = QSpinBox()
        self.spin_density.setRange(5, 50)
        self.spin_density.setValue(20)
        self.spin_density.setSuffix("%")

        self.lbl_top_edges = QLabel()
        self.spin_top_edges = QSpinBox()
        self.spin_top_edges.setRange(5, 150)
        self.spin_top_edges.setValue(35)
        self.spin_top_edges.valueChanged.connect(self.top_edges_changed.emit)

        form.addRow(self.lbl_measure, self.combo_measure)
        form.addRow(self.lbl_band, self.combo_band)
        form.addRow(self.lbl_segment, self.combo_segment)
        form.addRow(self.lbl_density, self.spin_density)
        form.addRow(self.lbl_top_edges, self.spin_top_edges)

        self.chk_dynamic = QCheckBox()
        self.chk_dynamic.setChecked(True)

        btn_row = QHBoxLayout()
        self.btn_build_graph = QPushButton()
        self.btn_build_graph.setProperty("accent", "true")
        self.btn_build_graph.setEnabled(False)

        self.btn_clear_graph = QPushButton()
        self.btn_clear_graph.setEnabled(False)

        btn_row.addWidget(self.btn_build_graph, stretch=2)
        btn_row.addWidget(self.btn_clear_graph, stretch=1)

        p_lay.addLayout(form)
        p_lay.addWidget(self.chk_dynamic)
        p_lay.addLayout(btn_row)
        layout.addWidget(self.gb_params)

        # 2. Метрики, синхронизация динамики A(t) с общим «▶ Старт» и таблица топ-рёбер
        self.gb_metrics = QGroupBox()
        m_lay = QVBoxLayout(self.gb_metrics)
        m_lay.setSpacing(6)

        self.lbl_metrics_summary = QLabel()
        self.lbl_metrics_summary.setWordWrap(True)

        self.chk_sync_dyn_playback = QCheckBox()
        self.chk_sync_dyn_playback.setChecked(True)
        self.chk_sync_dyn_playback.setVisible(False)
        self.chk_sync_dyn_playback.toggled.connect(self.dynamic_sync_toggled.emit)

        self.lbl_dyn_status = QLabel()
        self.lbl_dyn_status.setWordWrap(True)
        self.lbl_dyn_status.setVisible(False)

        self.table_edges = QTableWidget(0, 3)
        self.table_edges.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_edges.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_edges.verticalHeader().setVisible(False)
        hdr = self.table_edges.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table_edges.setMinimumHeight(140)
        self.table_edges.setMaximumHeight(200)
        self.table_edges.cellClicked.connect(self._on_edge_clicked)

        m_lay.addWidget(self.lbl_metrics_summary)
        m_lay.addWidget(self.chk_sync_dyn_playback)
        m_lay.addWidget(self.lbl_dyn_status)
        m_lay.addWidget(self.table_edges)
        layout.addWidget(self.gb_metrics)

        # 3. Пересборка динамического датасета для ИИ
        self.gb_dataset = QGroupBox()
        d_lay = QVBoxLayout(self.gb_dataset)
        d_lay.setSpacing(5)

        man_row = QHBoxLayout()
        self.edit_manifest = QLineEdit("data/processed/phase2/manifest.json")
        self.btn_browse_manifest = QPushButton("...")
        self.btn_browse_manifest.setFixedWidth(30)
        self.btn_browse_manifest.clicked.connect(self._browse_manifest)
        man_row.addWidget(self.edit_manifest, stretch=1)
        man_row.addWidget(self.btn_browse_manifest)

        self.btn_rebuild_npz = QPushButton()
        self.lbl_dataset_status = QLabel()
        self.lbl_dataset_status.setWordWrap(True)

        d_lay.addLayout(man_row)
        d_lay.addWidget(self.btn_rebuild_npz)
        d_lay.addWidget(self.lbl_dataset_status)
        layout.addWidget(self.gb_dataset)

        layout.addStretch(1)
        self.retranslate("ru")

    def _browse_manifest(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать manifest.json", self.edit_manifest.text(), "JSON (*.json)"
        )
        if path:
            self.edit_manifest.setText(path)

    def _on_edge_clicked(self, row: int, _col: int) -> None:
        item = self.table_edges.item(row, 0)
        if item is not None:
            pair = item.data(Qt.ItemDataRole.UserRole)
            if pair is not None:
                self.edge_selected.emit(int(pair[0]), int(pair[1]))

    def set_graph_result(self, result: dict[str, Any]) -> None:
        gm = result["global_metrics"]
        if self._lang == "en":
            txt = (
                f"<b>{result['measure'].upper()}</b> ({result['band_label']}, windows={result['n_windows']})<br>"
                f"Mean conn: <b>{gm['mean_conn']:.4f}</b> | "
                f"Efficiency: <b>{gm['global_efficiency']:.4f}</b><br>"
                f"Clustering: <b>{gm['mean_clustering']:.4f}</b> | "
                f"Inter-Intra: <b>{gm['interhemi_diff']:+.4f}</b>"
            )
        else:
            txt = (
                f"<b>{result['measure'].upper()}</b> ({result['band_label']}, окон={result['n_windows']})<br>"
                f"Ср. связность: <b>{gm['mean_conn']:.4f}</b> | "
                f"Эффективность: <b>{gm['global_efficiency']:.4f}</b><br>"
                f"Кластеризация: <b>{gm['mean_clustering']:.4f}</b> | "
                f"Меж-Внутр: <b>{gm['interhemi_diff']:+.4f}</b>"
            )
        self.lbl_metrics_summary.setText(txt)

        edges = result.get("top_edges", [])
        self.table_edges.setRowCount(len(edges))
        for r_idx, e in enumerate(edges):
            it_a = QTableWidgetItem(str(e["loc_i"]))
            it_a.setData(Qt.ItemDataRole.UserRole, (int(e["roi_i"]), int(e["roi_j"])))
            it_b = QTableWidgetItem(str(e["loc_j"]))
            it_w = QTableWidgetItem(f"{float(e['weight']):.3f}")
            it_w.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table_edges.setItem(r_idx, 0, it_a)
            self.table_edges.setItem(r_idx, 1, it_b)
            self.table_edges.setItem(r_idx, 2, it_w)

        dyn_times = result.get("dynamic_times")
        self._has_dynamic = dyn_times is not None and len(dyn_times) >= 2
        self.chk_sync_dyn_playback.setVisible(self._has_dynamic)
        self.lbl_dyn_status.setVisible(self._has_dynamic)
        if self._has_dynamic:
            self.chk_sync_dyn_playback.blockSignals(True)
            self.chk_sync_dyn_playback.setChecked(True)
            self.chk_sync_dyn_playback.blockSignals(False)
            self.set_dynamic_window_status(0, len(dyn_times), float(dyn_times[0]))

        self.btn_clear_graph.setEnabled(True)

    def set_dynamic_window_status(self, idx: int, total: int, t_sec: float) -> None:
        if not self._has_dynamic:
            return
        if self._lang == "en":
            self.lbl_dyn_status.setText(
                f"<b>Dynamic A(t):</b> window {idx + 1}/{total} ({t_sec:.1f} s) — synced with ▶ Play / timeline"
            )
        else:
            self.lbl_dyn_status.setText(
                f"<b>Динамика A(t):</b> окно {idx + 1}/{total} ({t_sec:.1f} с) — управляется общей шкалой и ▶ Старт"
            )

    def set_static_graph_status(self) -> None:
        if not self._has_dynamic:
            return
        self.lbl_dyn_status.setText(
            "<b>Mode:</b> static average graph (check above to animate with ▶ Play)"
            if self._lang == "en"
            else "<b>Режим:</b> статический граф (включите галочку выше для анимации по ▶ Старт)"
        )

    def clear_dynamic_controls(self) -> None:
        self._has_dynamic = False
        self.chk_sync_dyn_playback.setVisible(False)
        self.lbl_dyn_status.setVisible(False)

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.gb_params.setTitle(tr("grp_graph_params", lang))
        self.lbl_measure.setText(tr("lbl_graph_measure", lang))
        self.lbl_band.setText(tr("lbl_band", lang))
        for idx, (_bid, key) in enumerate(_GRAPH_BANDS):
            self.combo_band.setItemText(idx, tr(key, lang))
        self.lbl_segment.setText(tr("lbl_graph_segment", lang))
        self.combo_segment.setItemText(0, tr("seg_all", lang))
        self.combo_segment.setItemText(1, tr("seg_ec", lang))
        self.combo_segment.setItemText(2, tr("seg_eo", lang))
        self.lbl_density.setText(tr("lbl_graph_density", lang))
        self.lbl_top_edges.setText(tr("lbl_graph_top_edges", lang))
        self.chk_dynamic.setText(tr("chk_graph_dynamic", lang))
        self.btn_build_graph.setText(tr("btn_build_graph", lang))
        self.btn_clear_graph.setText(tr("btn_clear_graph", lang))
        self.gb_metrics.setTitle(tr("grp_graph_metrics", lang))
        self.chk_sync_dyn_playback.setText(
            "Animate A(t) with main ▶ Play & timeline"
            if lang == "en"
            else "Анимировать A(t) по общей шкале (▶ Старт)"
        )
        self.table_edges.setHorizontalHeaderLabels(
            ["ROI A", "ROI B", "Weight" if lang == "en" else "Вес"]
        )
        self.gb_dataset.setTitle(tr("grp_dataset_build", lang))
        self.btn_rebuild_npz.setText(tr("btn_rebuild_npz", lang))
        if not self.lbl_metrics_summary.text():
            self.lbl_metrics_summary.setText(
                "Compute sLORETA and click «Build Graph»."
                if lang == "en"
                else "Рассчитайте sLORETA и нажмите «Построить граф»."
            )