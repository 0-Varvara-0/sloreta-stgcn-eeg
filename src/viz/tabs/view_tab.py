from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.viz.config import AVAILABLE_COLORMAPS
from src.viz.i18n import tr


class ViewTab(QWidget):
    """Вкладка управления слоями 3D-модели и рейтингами активности."""

    roi_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "ru"
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # Слои 3D-сцены
        self.gb_layers = QGroupBox()
        l_lay = QVBoxLayout(self.gb_layers)
        l_lay.setSpacing(6)

        row1 = QHBoxLayout()
        self.chk_scalp = QCheckBox()
        self.chk_scalp.setChecked(True)
        self.chk_electrodes = QCheckBox()
        self.chk_electrodes.setChecked(True)
        row1.addWidget(self.chk_scalp)
        row1.addWidget(self.chk_electrodes)

        row1b = QHBoxLayout()
        self.chk_elec_labels = QCheckBox()
        self.chk_elec_labels.setChecked(True)
        self.chk_conn_edges = QCheckBox()
        self.chk_conn_edges.setChecked(True)
        row1b.addWidget(self.chk_elec_labels)
        row1b.addWidget(self.chk_conn_edges)

        row2 = QHBoxLayout()
        self.chk_lh = QCheckBox()
        self.chk_lh.setChecked(True)
        self.chk_rh = QCheckBox()
        self.chk_rh.setChecked(True)
        row2.addWidget(self.chk_lh)
        row2.addWidget(self.chk_rh)

        cmap_row = QHBoxLayout()
        self.lbl_cmap = QLabel()
        self.combo_cmap = QComboBox()
        for cmap in AVAILABLE_COLORMAPS:
            self.combo_cmap.addItem(cmap, cmap)
        cmap_row.addWidget(self.lbl_cmap)
        cmap_row.addWidget(self.combo_cmap, stretch=1)

        self.lbl_thresh = QLabel()
        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(0, 90)
        self.slider_thresh.setValue(20)

        self.lbl_cortex_opacity = QLabel()
        self.slider_cortex_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_cortex_opacity.setRange(15, 100)
        self.slider_cortex_opacity.setValue(100)

        l_lay.addLayout(row1)
        l_lay.addLayout(row1b)
        l_lay.addLayout(row2)
        l_lay.addLayout(cmap_row)
        l_lay.addWidget(self.lbl_thresh)
        l_lay.addWidget(self.slider_thresh)
        l_lay.addWidget(self.lbl_cortex_opacity)
        l_lay.addWidget(self.slider_cortex_opacity)
        layout.addWidget(self.gb_layers)

        # Топ-5 корковых зон
        self.gb_top_rois = QGroupBox()
        tr_lay = QVBoxLayout(self.gb_top_rois)
        self.list_top_rois = QListWidget()
        self.list_top_rois.setMaximumHeight(130)
        self.list_top_rois.itemClicked.connect(self._on_roi_item_clicked)
        tr_lay.addWidget(self.list_top_rois)
        layout.addWidget(self.gb_top_rois)

        # Топ-5 электродов ЭЭГ
        self.gb_top_elecs = QGroupBox()
        te_lay = QVBoxLayout(self.gb_top_elecs)
        self.list_top_elecs = QListWidget()
        self.list_top_elecs.setMaximumHeight(125)
        te_lay.addWidget(self.list_top_elecs)
        layout.addWidget(self.gb_top_elecs)

        layout.addStretch(1)
        self.retranslate("ru")

    def _on_roi_item_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is not None:
            self.roi_selected.emit(int(idx))

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.gb_layers.setTitle(tr("grp_layers", lang))
        self.chk_scalp.setText(tr("chk_scalp", lang))
        self.chk_electrodes.setText(tr("chk_electrodes", lang))
        self.chk_elec_labels.setText(tr("chk_elec_labels", lang))
        self.chk_conn_edges.setText(tr("chk_conn_edges", lang))
        self.chk_lh.setText(tr("chk_lh", lang))
        self.chk_rh.setText(tr("chk_rh", lang))
        self.lbl_cmap.setText(tr("lbl_cmap", lang))
        self.lbl_thresh.setText(tr("lbl_thresh", lang, val=self.slider_thresh.value()))
        self.lbl_cortex_opacity.setText(
            tr("lbl_cortex_opacity", lang, val=self.slider_cortex_opacity.value())
        )
        self.gb_top_rois.setTitle(tr("grp_top_rois", lang))
        self.list_top_rois.setToolTip(tr("tip_top_rois", lang))
        self.gb_top_elecs.setTitle(tr("grp_top_elecs", lang))
