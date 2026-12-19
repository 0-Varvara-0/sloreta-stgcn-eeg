from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.analysis.group_comparison import BAND_SPECS
from src.analysis.state_comparison import STATE_ALGORITHMS
from src.viz.i18n import tr


class DiagnosticsTab(QWidget):
    """Вкладка комплексного мультисравнения файлов сессии, ИИ-диагностики и обучения MiniBrainNetCNN."""

    reopen_report_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "ru"
        self._build_ui()
        self.refresh_paths_metadata()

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

        # 1. Комплексная диагностика и мультисравнение (главный рабочий блок)
        self.gb_diag = QGroupBox()
        dg_lay = QVBoxLayout(self.gb_diag)
        dg_lay.setSpacing(6)

        dg_form = QFormLayout()
        dg_form.setSpacing(5)

        self.lbl_source = QLabel("Источник данных:")
        self.combo_source = QComboBox()
        self.combo_source.addItem("Файлы текущей сессии (галочки сверху)", "session")
        self.combo_source.addItem("Готовая база (.npz)", "npz")
        self.combo_source.currentIndexChanged.connect(self._update_mode_controls)

        self.lbl_session_hint = QLabel("В сессии пока нет файлов — добавьте 2+ файлов сверху.")
        self.lbl_session_hint.setWordWrap(True)
        self.lbl_session_hint.setStyleSheet("color: #64748b; font-size: 11px;")

        # Режимы для сессии
        self.lbl_session_mode = QLabel("Режим сравнения:")
        self.combo_session_mode = QComboBox()
        self.combo_session_mode.addItem("Все выбранные между собой (2, 3, 4+)", "session_all")
        self.combo_session_mode.addItem("Один опорный файл против остальных", "session_one_vs_all")
        self.combo_session_mode.addItem("Только текущая открытая запись", "current_recording")
        self.combo_session_mode.currentIndexChanged.connect(self._update_mode_controls)

        self.lbl_focus_file = QLabel("Опорный файл:")
        self.combo_focus_file = QComboBox()

        self.lbl_cur_seg = QLabel("Сегмент анализа:")
        self.combo_cur_seg = QComboBox()
        self.combo_cur_seg.addItem("Открытые глаза (ОГ)", "eo")
        self.combo_cur_seg.addItem("Закрытые глаза (ЗГ)", "ec")
        self.combo_cur_seg.addItem("Вся запись", "all")

        # Конвейер для сессионного мультисравнения
        self.pipeline_box = QWidget()
        p_lay = QVBoxLayout(self.pipeline_box)
        p_lay.setContentsMargins(0, 4, 0, 2)
        p_lay.setSpacing(4)

        self.lbl_pipe_title = QLabel("<b>Что включить в прогон по выбранным файлам:</b>")
        self.chk_pipe_auto_sloreta = QCheckBox("Авто-обработка и sLORETA (если ещё не посчитано)")
        self.chk_pipe_auto_sloreta.setChecked(True)

        algo_row = QHBoxLayout()
        algo_row.setContentsMargins(0, 0, 0, 0)
        self.chk_pipe_algo = QCheckBox("Алгоритм:")
        self.chk_pipe_algo.setChecked(True)
        self.combo_pipe_algo = QComboBox()
        for spec in STATE_ALGORITHMS:
            self.combo_pipe_algo.addItem(spec["label_ru"], spec["id"])
        self.chk_pipe_algo.toggled.connect(self.combo_pipe_algo.setEnabled)
        algo_row.addWidget(self.chk_pipe_algo)
        algo_row.addWidget(self.combo_pipe_algo, stretch=1)

        graph_row = QHBoxLayout()
        graph_row.setContentsMargins(0, 0, 0, 0)
        self.chk_pipe_graph = QCheckBox("Граф dwPLI:")
        self.chk_pipe_graph.setChecked(True)
        self.combo_pipe_band = QComboBox()
        for b in BAND_SPECS:
            self.combo_pipe_band.addItem(b["label_ru"], b["id"])
        self.combo_pipe_band.setCurrentIndex(2)  # Альфа
        self.chk_pipe_graph.toggled.connect(self.combo_pipe_band.setEnabled)
        graph_row.addWidget(self.chk_pipe_graph)
        graph_row.addWidget(self.combo_pipe_band, stretch=1)

        self.chk_pipe_ai = QCheckBox("Итоговая оценка нейросети (MiniBrainNetCNN)")
        self.chk_pipe_ai.setChecked(True)

        p_lay.addWidget(self.lbl_pipe_title)
        p_lay.addWidget(self.chk_pipe_auto_sloreta)
        p_lay.addLayout(algo_row)
        p_lay.addLayout(graph_row)
        p_lay.addWidget(self.chk_pipe_ai)

        # Режимы для готовой базы .npz
        self.lbl_diag_mode = QLabel()
        self.combo_diag_mode = QComboBox()
        self.combo_diag_mode.addItem("", "single_npz")
        self.combo_diag_mode.addItem("", "transition")
        self.combo_diag_mode.addItem("", "pair_subjects")
        self.combo_diag_mode.addItem("", "one_vs_all")
        self.combo_diag_mode.addItem("", "cohort")
        self.combo_diag_mode.currentIndexChanged.connect(self._update_mode_controls)

        self.lbl_subj_a = QLabel("Испытуемый A:")
        self.combo_subj_a = QComboBox()

        self.lbl_subj_b = QLabel("Испытуемый B:")
        self.combo_subj_b = QComboBox()

        self.chk_by_transition = QCheckBox("Сравнивать по переходу (A → B)")
        self.chk_by_transition.stateChanged.connect(self._update_mode_controls)

        self.lbl_cond_a = QLabel("Условие A:")
        self.combo_cond_a = QComboBox()

        self.lbl_cond_b = QLabel("Условие B:")
        self.combo_cond_b = QComboBox()

        dg_form.addRow(self.lbl_source, self.combo_source)
        dg_form.addRow(self.lbl_session_mode, self.combo_session_mode)
        dg_form.addRow(self.lbl_focus_file, self.combo_focus_file)
        dg_form.addRow(self.lbl_cur_seg, self.combo_cur_seg)
        dg_form.addRow(self.lbl_diag_mode, self.combo_diag_mode)
        dg_form.addRow(self.lbl_subj_a, self.combo_subj_a)
        dg_form.addRow(self.lbl_subj_b, self.combo_subj_b)
        dg_form.addRow("", self.chk_by_transition)
        dg_form.addRow(self.lbl_cond_a, self.combo_cond_a)
        dg_form.addRow(self.lbl_cond_b, self.combo_cond_b)

        self.btn_run_diag = QPushButton()
        self.btn_run_diag.setProperty("accent", "true")

        self.btn_open_last_report = QPushButton("Открыть последний отчёт")
        self.btn_open_last_report.setEnabled(False)
        self.btn_open_last_report.clicked.connect(self.reopen_report_requested.emit)

        self.lbl_diag_summary = QLabel()
        self.lbl_diag_summary.setWordWrap(True)

        dg_lay.addLayout(dg_form)
        dg_lay.addWidget(self.lbl_session_hint)
        dg_lay.addWidget(self.pipeline_box)
        dg_lay.addWidget(self.btn_run_diag)
        dg_lay.addWidget(self.btn_open_last_report)
        dg_lay.addWidget(self.lbl_diag_summary)
        layout.addWidget(self.gb_diag)

        # 2. Файлы модели и базы .npz
        self.gb_files = QGroupBox("Файлы модели и базы")
        f_lay = QVBoxLayout(self.gb_files)
        f_lay.setSpacing(5)

        m_row = QHBoxLayout()
        self.edit_model_path = QLineEdit("artifacts/brainnet_eo_core5_rosso.pt")
        self.btn_browse_model = QPushButton("...")
        self.btn_browse_model.setFixedWidth(30)
        self.btn_browse_model.clicked.connect(self._browse_model)
        m_row.addWidget(QLabel("Модель:"))
        m_row.addWidget(self.edit_model_path, stretch=1)
        m_row.addWidget(self.btn_browse_model)

        n_row = QHBoxLayout()
        self.edit_npz_path = QLineEdit("results/phase3b/dynamic_dwpli.npz")
        self.btn_browse_npz = QPushButton("...")
        self.btn_browse_npz.setFixedWidth(30)
        self.btn_browse_npz.clicked.connect(self._browse_npz)
        n_row.addWidget(QLabel("База .npz:"))
        n_row.addWidget(self.edit_npz_path, stretch=1)
        n_row.addWidget(self.btn_browse_npz)

        self.lbl_model_info = QLabel()
        self.lbl_model_info.setWordWrap(True)

        f_lay.addLayout(m_row)
        f_lay.addLayout(n_row)
        f_lay.addWidget(self.lbl_model_info)
        layout.addWidget(self.gb_files)

        # 3. Обучение MiniBrainNetCNN
        self.gb_train = QGroupBox()
        tr_lay = QVBoxLayout(self.gb_train)
        tr_lay.setSpacing(6)

        tr_form = QFormLayout()
        tr_form.setSpacing(5)

        self.lbl_ai_state = QLabel()
        self.combo_train_state = QComboBox()
        self.combo_train_state.addItems(["EO", "EC"])

        self.lbl_ai_bands = QLabel()
        self.combo_train_bands = QComboBox()
        self.combo_train_bands.addItems(["core5", "no_beta4", "all7"])

        self.lbl_ai_epochs = QLabel()
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(20, 300)
        self.spin_epochs.setValue(80)

        self.lbl_ai_holdout = QLabel()
        self.combo_holdout = QComboBox()
        self.combo_holdout.addItem("Нет (обучить на всех)", "")

        tr_form.addRow(self.lbl_ai_state, self.combo_train_state)
        tr_form.addRow(self.lbl_ai_bands, self.combo_train_bands)
        tr_form.addRow(self.lbl_ai_epochs, self.spin_epochs)
        tr_form.addRow(self.lbl_ai_holdout, self.combo_holdout)

        self.lbl_ai_feats = QLabel()
        self.chk_feat_psd = QCheckBox("Спектральная мощность (log-PSD)")
        self.chk_feat_psd.setChecked(True)
        self.chk_feat_morlet = QCheckBox("Вейвлет-энтропия Россо Morlet (H_WS)")
        self.chk_feat_dyadic = QCheckBox("Вейвлет-энтропия Россо Октавная (H_WS)")
        self.chk_feat_hpe = QCheckBox("Перестановочная энтропия (H_PE)")
        self.chk_feat_cmpr = QCheckBox("Статистическая сложность Россо (C_MPR)")

        self.btn_train_model = QPushButton()
        self.lbl_train_status = QLabel()
        self.lbl_train_status.setWordWrap(True)

        tr_lay.addLayout(tr_form)
        tr_lay.addWidget(self.lbl_ai_feats)
        tr_lay.addWidget(self.chk_feat_psd)
        tr_lay.addWidget(self.chk_feat_morlet)
        tr_lay.addWidget(self.chk_feat_dyadic)
        tr_lay.addWidget(self.chk_feat_hpe)
        tr_lay.addWidget(self.chk_feat_cmpr)
        tr_lay.addWidget(self.btn_train_model)
        tr_lay.addWidget(self.lbl_train_status)
        layout.addWidget(self.gb_train)

        layout.addStretch(1)
        self.retranslate("ru")
        self._update_mode_controls()

    def active_mode(self) -> str:
        """Возвращает унифицированный код выбранного режима анализа."""
        if str(self.combo_source.currentData() or "session") == "session":
            return str(self.combo_session_mode.currentData() or "session_all")
        return str(self.combo_diag_mode.currentData() or "single_npz")

    def update_session_files(
        self,
        items: list[dict[str, Any]],
        checked_ids: list[str],
    ) -> None:
        checked_set = set(checked_ids)
        checked_items = [it for it in items if str(it["id"]) in checked_set]

        prev_focus = self.combo_focus_file.currentData()
        self.combo_focus_file.blockSignals(True)
        self.combo_focus_file.clear()
        for it in checked_items:
            self.combo_focus_file.addItem(str(it["name"]), str(it["id"]))
        if prev_focus is not None:
            idx = self.combo_focus_file.findData(prev_focus)
            if idx >= 0:
                self.combo_focus_file.setCurrentIndex(idx)
        self.combo_focus_file.blockSignals(False)

        n_chk = len(checked_items)
        if n_chk == 0:
            self.lbl_session_hint.setText(
                "Отметьте галочками нужные файлы в панели «Сессия записей» сверху."
                if self._lang == "ru"
                else "Check recordings in the Session panel above."
            )
        else:
            names_preview = ", ".join(str(it["name"]) for it in checked_items[:3])
            if n_chk > 3:
                names_preview += f" +{n_chk - 3}"
            self.lbl_session_hint.setText(
                f"Выбрано в сессии: {n_chk} ({names_preview})"
                if self._lang == "ru"
                else f"Selected in session: {n_chk} ({names_preview})"
            )

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать модель (.pt)", self.edit_model_path.text(), "PyTorch (*.pt)"
        )
        if path:
            self.edit_model_path.setText(path)
            self.refresh_paths_metadata()

    def _browse_npz(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать датасет (.npz)", self.edit_npz_path.text(), "NumPy (*.npz)"
        )
        if path:
            self.edit_npz_path.setText(path)
            self.refresh_paths_metadata()

    def selected_nl_features(self) -> list[str]:
        out: list[str] = []
        if self.chk_feat_morlet.isChecked():
            out.append("h_ws_morlet")
        if self.chk_feat_dyadic.isChecked():
            out.append("h_ws_dyadic")
        if self.chk_feat_hpe.isChecked():
            out.append("h_pe")
        if self.chk_feat_cmpr.isChecked():
            out.append("c_mpr")
        return out

    def refresh_paths_metadata(self) -> None:
        info_lines: list[str] = []

        m_path = Path(self.edit_model_path.text().strip())
        if m_path.exists():
            try:
                ckpt = torch.load(m_path, map_location="cpu", weights_only=False)
                ver = ckpt.get("version", 1)
                st = ckpt.get("state", "?")
                bs = ckpt.get("band_set", "?")
                nl = ckpt.get("nl_features", [])
                nl_s = ", ".join(nl) if nl else "нет"
                psd_s = "да" if ckpt.get("use_psd_feat", True) else "нет"
                info_lines.append(
                    f"<b>Модель v{ver}:</b> {st}, {bs} | PSD: {psd_s} | Россо: {nl_s}"
                )
            except Exception as exc:
                info_lines.append(f"Ошибка чтения модели: {exc}")
        else:
            info_lines.append("Модель не найдена (обучите или выберите файл .pt).")

        n_path = Path(self.edit_npz_path.text().strip())
        if n_path.exists():
            try:
                npz = np.load(n_path, allow_pickle=False)
                subjects = [str(s) for s in npz["subjects"]]
                conditions = [str(c) for c in npz["conditions"]]
                has_nl = "rec_nl_mean" in npz
                info_lines.append(
                    f"<b>База .npz:</b> {len(subjects)} исп., условия {conditions} | "
                    f"признаки Россо: {'есть' if has_nl else 'нет (пересоберите во вкладке 4)'}"
                )
                self._populate_combos(subjects, conditions)
            except Exception as exc:
                info_lines.append(f"Ошибка чтения .npz: {exc}")
        else:
            info_lines.append("База .npz не найдена.")

        self.lbl_model_info.setText("<br>".join(info_lines))

    def _populate_combos(self, subjects: list[str], conditions: list[str]) -> None:
        prev_a = self.combo_subj_a.currentText()
        prev_b = self.combo_subj_b.currentText()
        prev_ca = self.combo_cond_a.currentText()
        prev_cb = self.combo_cond_b.currentText()
        prev_h = self.combo_holdout.currentData()

        for cb, prev in ((self.combo_subj_a, prev_a), (self.combo_subj_b, prev_b)):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(subjects)
            if prev in subjects:
                cb.setCurrentText(prev)
            elif cb is self.combo_subj_b and len(subjects) > 1:
                cb.setCurrentIndex(1)
            cb.blockSignals(False)

        self.combo_holdout.blockSignals(True)
        self.combo_holdout.clear()
        self.combo_holdout.addItem("Нет (обучить на всех)", "")
        for s in subjects:
            self.combo_holdout.addItem(s, s)
        if prev_h in subjects:
            self.combo_holdout.setCurrentIndex(subjects.index(prev_h) + 1)
        self.combo_holdout.blockSignals(False)

        for cb, prev, default_cond in (
            (self.combo_cond_a, prev_ca, "fon"),
            (self.combo_cond_b, prev_cb, "own"),
        ):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(conditions)
            if prev in conditions:
                cb.setCurrentText(prev)
            elif default_cond in conditions:
                cb.setCurrentText(default_cond)
            cb.blockSignals(False)

    def _update_mode_controls(self) -> None:
        src = str(self.combo_source.currentData() or "session")
        is_session = src == "session"
        s_mode = str(self.combo_session_mode.currentData() or "session_all")
        n_mode = str(self.combo_diag_mode.currentData() or "single_npz")
        by_tr = self.chk_by_transition.isChecked()

        show_session_multi = is_session and s_mode in ("session_all", "session_one_vs_all")
        show_focus = is_session and s_mode == "session_one_vs_all"

        show_sa = (not is_session) and n_mode in ("single_npz", "transition", "pair_subjects", "one_vs_all")
        show_sb = (not is_session) and n_mode == "pair_subjects"
        show_chk_tr = (not is_session) and n_mode in ("pair_subjects", "one_vs_all", "cohort")
        show_ca = not is_session
        show_cb = (not is_session) and ((n_mode == "transition") or (show_chk_tr and by_tr))

        for w, vis in (
            (self.lbl_session_mode, is_session),
            (self.combo_session_mode, is_session),
            (self.lbl_focus_file, show_focus),
            (self.combo_focus_file, show_focus),
            (self.lbl_cur_seg, is_session),
            (self.combo_cur_seg, is_session),
            (self.lbl_session_hint, show_session_multi),
            (self.pipeline_box, show_session_multi),
            (self.lbl_diag_mode, not is_session),
            (self.combo_diag_mode, not is_session),
            (self.lbl_subj_a, show_sa),
            (self.combo_subj_a, show_sa),
            (self.lbl_subj_b, show_sb),
            (self.combo_subj_b, show_sb),
            (self.chk_by_transition, show_chk_tr),
            (self.lbl_cond_a, show_ca),
            (self.combo_cond_a, show_ca),
            (self.lbl_cond_b, show_cb),
            (self.combo_cond_b, show_cb),
        ):
            w.setVisible(vis)

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.gb_diag.setTitle(tr("grp_ai_diag", lang))
        self.lbl_source.setText("Data source:" if lang == "en" else "Источник данных:")
        self.combo_source.setItemText(
            0,
            "Current session files (checked above)" if lang == "en" else "Файлы текущей сессии (галочки сверху)",
        )
        self.combo_source.setItemText(
            1,
            "Precomputed dataset (.npz)" if lang == "en" else "Готовая база (.npz)",
        )

        self.lbl_session_mode.setText("Comparison mode:" if lang == "en" else "Режим сравнения:")
        self.combo_session_mode.setItemText(
            0, "All checked files pairwise (2, 3, 4+)" if lang == "en" else "Все выбранные между собой (2, 3, 4+)"
        )
        self.combo_session_mode.setItemText(
            1, "One focus file vs others" if lang == "en" else "Один опорный файл против остальных"
        )
        self.combo_session_mode.setItemText(
            2, tr("diag_mode_current", lang)
        )
        self.lbl_focus_file.setText("Focus file:" if lang == "en" else "Опорный файл:")

        lbl_key = "label_en" if lang == "en" else "label_ru"
        for idx, spec in enumerate(STATE_ALGORITHMS):
            self.combo_pipe_algo.setItemText(idx, str(spec[lbl_key]))
        for idx, b in enumerate(BAND_SPECS):
            self.combo_pipe_band.setItemText(idx, str(b[lbl_key]))

        self.lbl_diag_mode.setText(tr("lbl_diag_mode", lang))
        self.combo_diag_mode.setItemText(0, tr("diag_mode_single", lang))
        self.combo_diag_mode.setItemText(1, tr("diag_mode_trans", lang))
        self.combo_diag_mode.setItemText(2, tr("diag_mode_pair", lang))
        self.combo_diag_mode.setItemText(3, tr("diag_mode_one_all", lang))
        self.combo_diag_mode.setItemText(4, tr("diag_mode_cohort", lang))
        self.btn_run_diag.setText(tr("btn_run_diag", lang))

        self.gb_train.setTitle(tr("grp_ai_train", lang))
        self.lbl_ai_state.setText(tr("lbl_ai_state", lang))
        self.lbl_ai_bands.setText(tr("lbl_ai_bands", lang))
        self.lbl_ai_epochs.setText(tr("lbl_ai_epochs", lang))
        self.lbl_ai_holdout.setText(tr("lbl_ai_holdout", lang))
        self.lbl_ai_feats.setText(tr("lbl_ai_feats", lang))
        self.btn_train_model.setText(tr("btn_train_model", lang))