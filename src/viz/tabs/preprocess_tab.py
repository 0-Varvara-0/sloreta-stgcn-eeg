from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.viz.i18n import tr


class PreprocessTab(QWidget):
    """Вкладка предварительной очистки ЭЭГ и нормализации карты коры."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.gb_filters = QGroupBox()
        f_lay = QVBoxLayout(self.gb_filters)
        f_lay.setSpacing(8)

        form = QFormLayout()
        form.setSpacing(6)

        self.lbl_lfreq = QLabel()
        self.spin_lfreq = QDoubleSpinBox()
        self.spin_lfreq.setRange(0.1, 40.0)
        self.spin_lfreq.setSingleStep(0.5)
        self.spin_lfreq.setValue(1.0)

        self.lbl_hfreq = QLabel()
        self.spin_hfreq = QDoubleSpinBox()
        self.spin_hfreq.setRange(5.0, 120.0)
        self.spin_hfreq.setSingleStep(1.0)
        self.spin_hfreq.setValue(40.0)

        form.addRow(self.lbl_lfreq, self.spin_lfreq)
        form.addRow(self.lbl_hfreq, self.spin_hfreq)

        self.chk_notch = QCheckBox()
        self.chk_notch.setChecked(True)

        self.chk_car = QCheckBox()
        self.chk_car.setChecked(True)

        self.chk_ica = QCheckBox()
        self.chk_ica.setChecked(False)

        self.chk_zscore = QCheckBox()
        self.chk_zscore.setChecked(True)

        self.btn_clean = QPushButton()
        self.btn_clean.setProperty("accent", "true")

        f_lay.addLayout(form)
        f_lay.addWidget(self.chk_notch)
        f_lay.addWidget(self.chk_car)
        f_lay.addWidget(self.chk_ica)
        f_lay.addWidget(self.chk_zscore)
        f_lay.addWidget(self.btn_clean)

        layout.addWidget(self.gb_filters)
        layout.addStretch(1)
        self.retranslate("ru")

    def retranslate(self, lang: str) -> None:
        self.gb_filters.setTitle(tr("grp_filters", lang))
        self.lbl_lfreq.setText(tr("lbl_lfreq", lang))
        self.lbl_hfreq.setText(tr("lbl_hfreq", lang))
        suffix = tr("hz_suffix", lang)
        self.spin_lfreq.setSuffix(suffix)
        self.spin_hfreq.setSuffix(suffix)
        self.chk_notch.setText(tr("chk_notch", lang))
        self.chk_car.setText(tr("chk_car", lang))
        self.chk_ica.setText(tr("chk_ica", lang))
        self.chk_zscore.setText(tr("chk_zscore", lang))
        self.btn_clean.setText(tr("btn_clean", lang))
