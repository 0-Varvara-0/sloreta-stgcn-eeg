from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.analysis.state_comparison import (
    auto_detect_ec_eo_from_signal,
    extract_events_summary,
    guess_ec_eo_labels,
)
from src.preprocessing.signal_utils import clean_roi_matrix
from src.viz.brain_view_3d import BrainView3DWidget
from src.viz.config import DEFAULT_ELECTRODES, DEFAULT_SFREQ, get_ordered_roi_names
from src.viz.dialogs.state_report_dialog import StateComparisonDialog
from src.viz.eeg_plot_widget import EEGPlotWidget
from src.viz.i18n import tr, translate_roi_name
from src.viz.tabs.preprocess_tab import PreprocessTab
from src.viz.tabs.states_tab import StatesTab
from src.viz.tabs.view_tab import ViewTab
from src.viz.themes import DARK_THEME, LIGHT_THEME, build_qt_stylesheet, configure_pyqtgraph
from src.viz.workers import (
    LoadEEGWorker,
    LoadROIWorker,
    PreprocessWorker,
    SloretaWorker,
    StateComparisonWorker,
)

STATIC_SCALP_OPACITY = 0.15
PLAY_TICK_MS = 40


class BrainViewerApp(QMainWindow):
    """Главное окно десктопного приложения для анализа ЭЭГ и 3D-реконструкции sLORETA."""

    def __init__(self, subjects_dir: Path | None = None) -> None:
        super().__init__()
        self.resize(1560, 900)
        self._subjects_dir = Path(subjects_dir) if subjects_dir is not None else None

        self._lang: str = "ru"
        self._theme: dict[str, str] = LIGHT_THEME

        self._raw_eeg: mne.io.BaseRaw | mne.BaseEpochs | None = None
        self._clean_eeg: mne.io.BaseRaw | mne.BaseEpochs | None = None
        self._eeg_file_path: Path | None = None

        self._eeg_signals: np.ndarray | None = None
        self._eeg_ch_names: list[str] = []
        self._eeg_times: np.ndarray | None = None
        self._events_map: dict[str, list[tuple[float, float]]] = {}
        self._ec_intervals: list[tuple[float, float]] = []
        self._eo_intervals: list[tuple[float, float]] = []
        self._states_shown: bool = False

        self._roi_raw_data: np.ndarray | None = None
        self._roi_data: np.ndarray | None = None
        self._roi_names: list[str] = get_ordered_roi_names()
        self._roi_times: np.ndarray | None = None
        self._roi_sfreq: float = DEFAULT_SFREQ
        self._roi_file_path: Path | None = None

        self._state_result: dict[str, Any] | None = None
        self._state_cache_key: tuple | None = None
        self._is_tmap_mode: bool = False
        self._pending_state_compare: bool = False

        self._current_frame: int = 0
        self._current_time: float = 0.0
        self._vmax_dynamic: float = 1.0
        self._is_average_mode: bool = False
        self._selected_roi_idx: int | None = None
        self._last_displayed_vec: np.ndarray | None = None
        self._active_worker: Any = None

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(PLAY_TICK_MS)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._pending_render: tuple[int, bool] | None = None
        self._drag_render_timer = QTimer(self)
        self._drag_render_timer.setSingleShot(True)
        self._drag_render_timer.setInterval(16)
        self._drag_render_timer.timeout.connect(self._flush_pending_render)

        self._build_toolbar()
        self._build_ui()
        self._connect_signals()
        self._setup_shortcuts()
        self._apply_theme(LIGHT_THEME)
        self._retranslate_all()
        self._init_empty_state()

    # ------------------------------------------------------------------
    # Верхняя панель инструментов: «Файл ▾», «Рассчитать sLORETA», «Вид ▾»
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        self.toolbar = QToolBar(self)
        self.toolbar.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)

        # Выплывающее меню «Файл ▾»
        self.btn_file_menu = QToolButton()
        self.btn_file_menu.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.file_menu = QMenu(self.btn_file_menu)

        self.act_load_eeg = QAction(self)
        self.act_load_eeg.setShortcut(QKeySequence("Ctrl+O"))
        self.act_load_roi = QAction(self)
        self.act_save_roi = QAction(self)
        self.act_save_roi.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save_roi.setEnabled(False)
        self.act_clear_all = QAction(self)

        self.file_menu.addAction(self.act_load_eeg)
        self.file_menu.addAction(self.act_load_roi)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.act_save_roi)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.act_clear_all)
        self.btn_file_menu.setMenu(self.file_menu)

        # Кнопка основного расчёта sLORETA
        self.btn_run_sloreta = QPushButton()
        self.btn_run_sloreta.setProperty("accent", "true")
        self.btn_run_sloreta.setEnabled(False)

        # Выплывающее меню ракурсов «Вид ▾»
        self.btn_view_menu = QToolButton()
        self.btn_view_menu.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.view_menu = QMenu(self.btn_view_menu)
        self._cam_actions: dict[str, QAction] = {}
        for preset in ("front", "back", "top", "left", "right"):
            act = QAction(self)
            act.triggered.connect(lambda _, p=preset: self.brain_view.set_camera_preset(p))
            self.view_menu.addAction(act)
            self._cam_actions[preset] = act
        self.btn_view_menu.setMenu(self.view_menu)

        self.toolbar.addWidget(self.btn_file_menu)
        self.toolbar.addWidget(self.btn_run_sloreta)
        self.toolbar.addWidget(self.btn_view_menu)

        spacer = QWidget()
        spacer.setSizePolicy(
            spacer.sizePolicy().horizontalPolicy().Expanding,
            spacer.sizePolicy().verticalPolicy().Preferred,
        )
        self.toolbar.addWidget(spacer)

        self.btn_theme = QPushButton()
        self.btn_lang = QPushButton()
        self.toolbar.addWidget(self.btn_theme)
        self.toolbar.addWidget(self.btn_lang)

    # ------------------------------------------------------------------
    # Основная компоновка (левые вкладки + 3D + 2D)
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        left_panel = QWidget()
        left_panel.setFixedWidth(365)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        self.lbl_eeg_status = QLabel()
        self.lbl_eeg_status.setWordWrap(True)
        self.lbl_roi_status = QLabel()
        self.lbl_roi_status.setWordWrap(True)

        left_layout.addWidget(self.lbl_eeg_status)
        left_layout.addWidget(self.lbl_roi_status)

        self.tabs = QTabWidget()
        self.view_tab = ViewTab()
        self.prep_tab = PreprocessTab()
        self.states_tab = StatesTab()

        self.tabs.addTab(self.view_tab, "")
        self.tabs.addTab(self.prep_tab, "")
        self.tabs.addTab(self.states_tab, "")
        left_layout.addWidget(self.tabs, stretch=1)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(85)
        left_layout.addWidget(self.log_box)

        root_layout.addWidget(left_panel)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(6)

        self.brain_view = BrainView3DWidget(subjects_dir=self._subjects_dir)
        self.brain_view.set_scalp_opacity(STATIC_SCALP_OPACITY)
        self.brain_view.set_electrode_labels_visible(True)
        self._roi_names = self.brain_view.roi_names
        center_layout.addWidget(self.brain_view, stretch=1)

        self.lbl_cursor_state = QLabel()
        self.lbl_cursor_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cursor_state.setVisible(False)
        center_layout.addWidget(self.lbl_cursor_state)

        time_bar = QHBoxLayout()
        time_bar.setSpacing(6)

        self.btn_play = QPushButton()
        self.btn_play.setFixedWidth(84)

        self.btn_prev_frame = QPushButton()
        self.btn_prev_frame.setFixedWidth(74)

        self.btn_next_frame = QPushButton()
        self.btn_next_frame.setFixedWidth(74)

        self.combo_speed = QComboBox()
        self.combo_speed.addItem("0.5×", 0.5)
        self.combo_speed.addItem("1.0×", 1.0)
        self.combo_speed.addItem("2.0×", 2.0)
        self.combo_speed.addItem("4.0×", 4.0)
        self.combo_speed.setCurrentIndex(1)
        self.combo_speed.setFixedWidth(68)

        self.btn_average = QPushButton()
        self.btn_average.setCheckable(True)
        self.btn_average.setFixedWidth(82)

        self.slider_time = QSlider(Qt.Orientation.Horizontal)
        self.slider_time.setRange(0, 0)

        self.lbl_time = QLabel()
        self.lbl_time.setFixedWidth(165)
        self.lbl_time.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        time_bar.addWidget(self.btn_play)
        time_bar.addWidget(self.btn_prev_frame)
        time_bar.addWidget(self.btn_next_frame)
        time_bar.addWidget(self.combo_speed)
        time_bar.addWidget(self.btn_average)
        time_bar.addWidget(self.slider_time, stretch=1)
        time_bar.addWidget(self.lbl_time)
        center_layout.addLayout(time_bar)

        splitter.addWidget(center_panel)

        self.eeg_plot = EEGPlotWidget()
        splitter.addWidget(self.eeg_plot)
        splitter.setSizes([710, 480])

        root_layout.addWidget(splitter, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)

    def _connect_signals(self) -> None:
        self.act_load_eeg.triggered.connect(self._on_load_eeg_clicked)
        self.act_load_roi.triggered.connect(self._on_load_roi_clicked)
        self.act_save_roi.triggered.connect(self._on_save_roi_clicked)
        self.act_clear_all.triggered.connect(self._on_clear_all_clicked)
        self.btn_run_sloreta.clicked.connect(self._on_run_sloreta_clicked)

        self.btn_theme.clicked.connect(self._toggle_theme)
        self.btn_lang.clicked.connect(self._toggle_language)

        # Вкладка Обзор и 3D
        self.view_tab.chk_scalp.toggled.connect(self.brain_view.set_scalp_visible)
        self.view_tab.chk_electrodes.toggled.connect(self.brain_view.set_electrodes_visible)
        self.view_tab.chk_elec_labels.toggled.connect(self.brain_view.set_electrode_labels_visible)
        self.view_tab.chk_lh.toggled.connect(self._on_hemispheres_toggled)
        self.view_tab.chk_rh.toggled.connect(self._on_hemispheres_toggled)
        self.view_tab.combo_cmap.currentIndexChanged.connect(self._on_cmap_changed)
        self.view_tab.slider_thresh.valueChanged.connect(self._on_threshold_changed)
        self.view_tab.roi_selected.connect(self._on_roi_selected_from_list)

        # Вкладка Обработка
        self.prep_tab.btn_clean.clicked.connect(self._on_clean_clicked)
        self.prep_tab.chk_zscore.toggled.connect(self._on_zscore_toggled)

        # Вкладка Состояния ЗГ / ОГ
        self.states_tab.btn_detect_states.clicked.connect(self._on_detect_states_clicked)
        self.states_tab.btn_clear_states.clicked.connect(self._on_clear_states_clicked)
        self.states_tab.interval_selected.connect(self.eeg_plot.focus_interval)
        self.states_tab.btn_compare_states.clicked.connect(self._on_compare_states_clicked)
        self.states_tab.btn_toggle_tmap.toggled.connect(self._on_tmap_toggled)

        # Навигация по времени
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_prev_frame.clicked.connect(lambda: self._step_single_frame(-1))
        self.btn_next_frame.clicked.connect(lambda: self._step_single_frame(1))
        self.btn_average.toggled.connect(self._on_average_toggled)
        self.slider_time.valueChanged.connect(self._on_slider_frame_changed)
        self.eeg_plot.time_changed.connect(self._on_plot_time_changed)
        self.brain_view.roi_clicked.connect(self._on_brain_roi_clicked)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self._step_single_frame(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self._step_single_frame(1))
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_play)

    # ------------------------------------------------------------------
    # Тема и полная локализация RU / EN
    # ------------------------------------------------------------------

    def _apply_theme(self, theme: dict[str, str]) -> None:
        self._theme = theme
        configure_pyqtgraph(theme)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_qt_stylesheet(theme))
        self.brain_view.set_theme(theme)
        self.eeg_plot.set_theme(theme)
        self._update_theme_button_text()

    def _toggle_theme(self) -> None:
        new_theme = DARK_THEME if self._theme["name"] == "light" else LIGHT_THEME
        self._apply_theme(new_theme)

    def _update_theme_button_text(self) -> None:
        key = "tb_theme_light" if self._theme["name"] == "light" else "tb_theme_dark"
        self.btn_theme.setText(tr(key, self._lang))

    def _toggle_language(self) -> None:
        self._lang = "en" if self._lang == "ru" else "ru"
        self._state_cache_key = None
        self._retranslate_all()

    def _retranslate_all(self) -> None:
        lang = self._lang
        self.setWindowTitle(tr("app_title", lang))

        self.btn_file_menu.setText(tr("tb_file_menu", lang))
        self.act_load_eeg.setText(tr("tb_open_eeg", lang))
        self.act_load_roi.setText(tr("tb_open_npy", lang))
        self.act_save_roi.setText(tr("tb_save_npy", lang))
        self.act_clear_all.setText(tr("tb_reset", lang))
        self.btn_run_sloreta.setText(tr("tb_sloreta", lang))

        self.btn_view_menu.setText(tr("tb_view_menu", lang))
        for preset, act in self._cam_actions.items():
            act.setText(tr(f"tb_cam_{preset}", lang))

        self._update_theme_button_text()
        self.btn_lang.setText(tr("tb_lang", lang))

        self.tabs.setTabText(0, tr("tab_view", lang))
        self.tabs.setTabText(1, tr("tab_prep", lang))
        self.tabs.setTabText(2, tr("tab_states", lang))

        self.view_tab.retranslate(lang)
        self.prep_tab.retranslate(lang)
        self.states_tab.retranslate(lang)
        self.eeg_plot.retranslate(lang)

        self.btn_play.setText(
            tr("btn_pause" if self._play_timer.isActive() else "btn_play", lang)
        )
        self.btn_prev_frame.setText(tr("btn_prev_frame", lang))
        self.btn_next_frame.setText(tr("btn_next_frame", lang))
        self.btn_average.setText(tr("btn_average", lang))

        if self._raw_eeg is None:
            self.lbl_eeg_status.setText(tr("eeg_not_loaded", lang))
        if self._roi_data is None:
            self.lbl_roi_status.setText(tr("roi_not_loaded", lang))

        if self._states_shown:
            self.states_tab.populate_intervals_table(self._ec_intervals, self._eo_intervals)
            self._update_cursor_state_badge()
        if self._last_displayed_vec is not None:
            self._refresh_top_rois_list(self._last_displayed_vec)
        self._refresh_top_electrodes_list(self._current_time, full_record=self._is_average_mode)
        self.statusBar().showMessage(tr("status_ready", lang))

    def log(self, message: str) -> None:
        self.log_box.append(f"• {message}")
        self.statusBar().showMessage(message, 6000)

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self.progress_bar.setVisible(busy)
        self.act_load_eeg.setEnabled(not busy)
        self.act_load_roi.setEnabled(not busy)
        self.act_clear_all.setEnabled(not busy)
        self.act_save_roi.setEnabled(not busy and self._roi_data is not None)
        self.prep_tab.btn_clean.setEnabled(not busy)
        has_eeg = self._raw_eeg is not None or self._clean_eeg is not None
        self.btn_run_sloreta.setEnabled(not busy and has_eeg)
        self.states_tab.btn_compare_states.setEnabled(
            not busy and (has_eeg or self._roi_raw_data is not None)
        )
        if status_text:
            self.statusBar().showMessage(status_text)

    # ------------------------------------------------------------------
    # Инициализация и сброс
    # ------------------------------------------------------------------

    def _init_empty_state(self) -> None:
        self._reset_scene_to_empty(tr("status_ready", self._lang))

    def _clear_roi_state(self) -> None:
        self._roi_raw_data = None
        self._roi_data = None
        self._roi_times = None
        self._roi_file_path = None
        self._selected_roi_idx = None
        self._last_displayed_vec = None
        self._state_result = None
        self._state_cache_key = None
        self._is_tmap_mode = False

        self.act_save_roi.setEnabled(False)
        self.states_tab.btn_toggle_tmap.blockSignals(True)
        self.states_tab.btn_toggle_tmap.setChecked(False)
        self.states_tab.btn_toggle_tmap.setEnabled(False)
        self.states_tab.btn_toggle_tmap.blockSignals(False)

        self.lbl_roi_status.setText(tr("roi_not_loaded", self._lang))
        self.view_tab.list_top_rois.clear()
        self.brain_view.highlight_roi(None)
        self.brain_view.update_activity(
            np.zeros(len(self._roi_names), dtype=np.float32), vmax=1.0
        )

    def _reset_scene_to_empty(self, log_message: str) -> None:
        self._play_timer.stop()
        self.btn_play.setText(tr("btn_play", self._lang))

        self._raw_eeg = None
        self._clean_eeg = None
        self._eeg_file_path = None
        self._eeg_signals = None
        self._eeg_ch_names = []
        self._eeg_times = None
        self._events_map = {}
        self._ec_intervals = []
        self._eo_intervals = []
        self._states_shown = False

        self._current_frame = 0
        self._current_time = 0.0

        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False

        self.btn_run_sloreta.setEnabled(False)
        self.states_tab.btn_compare_states.setEnabled(False)
        self.states_tab.btn_detect_states.setEnabled(False)
        self.states_tab.btn_clear_states.setEnabled(False)
        self.states_tab.combo_ec_event.clear()
        self.states_tab.combo_eo_event.clear()
        self.states_tab.populate_intervals_table([], [])
        self.states_tab.lbl_state_summary.setText(tr("state_hint_empty", self._lang))

        self.lbl_eeg_status.setText(tr("eeg_not_loaded", self._lang))
        self.view_tab.list_top_elecs.clear()

        self.slider_time.blockSignals(True)
        self.slider_time.setRange(0, 0)
        self.slider_time.setValue(0)
        self.slider_time.blockSignals(False)

        self.eeg_plot.clear_data()
        self._clear_roi_state()
        self.brain_view.update_electrodes(DEFAULT_ELECTRODES)
        self.lbl_time.setText(tr("time_label", self._lang, t=0.0, cur=0, tot=0))
        self.lbl_cursor_state.setVisible(False)
        self.log(log_message)

    # ------------------------------------------------------------------
    # Разметка ЗГ / ОГ и единая кнопка отчёта сравнения
    # ------------------------------------------------------------------

    def _populate_event_combos(self) -> None:
        self.states_tab.combo_ec_event.blockSignals(True)
        self.states_tab.combo_eo_event.blockSignals(True)
        self.states_tab.combo_ec_event.clear()
        self.states_tab.combo_eo_event.clear()

        event_names = list(self._events_map.keys())
        for name in event_names:
            count = len(self._events_map[name])
            total_sec = sum(t1 - t0 for t0, t1 in self._events_map[name])
            caption = f"{name} ({count} × {total_sec:.1f}s)"
            self.states_tab.combo_ec_event.addItem(caption, name)
            self.states_tab.combo_eo_event.addItem(caption, name)

        ec_guess, eo_guess = guess_ec_eo_labels(event_names)
        if ec_guess is not None:
            idx = self.states_tab.combo_ec_event.findData(ec_guess)
            if idx >= 0:
                self.states_tab.combo_ec_event.setCurrentIndex(idx)
        elif len(event_names) >= 1:
            self.states_tab.combo_ec_event.setCurrentIndex(0)

        if eo_guess is not None:
            idx = self.states_tab.combo_eo_event.findData(eo_guess)
            if idx >= 0:
                self.states_tab.combo_eo_event.setCurrentIndex(idx)
        elif len(event_names) >= 2:
            self.states_tab.combo_eo_event.setCurrentIndex(1)

        self.states_tab.combo_ec_event.blockSignals(False)
        self.states_tab.combo_eo_event.blockSignals(False)

    def _compute_state_intervals(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]], str]:
        mode = str(self.states_tab.combo_detect_mode.currentData() or "auto")
        source_eeg = self._clean_eeg if self._clean_eeg is not None else self._raw_eeg

        ec_ints: list[tuple[float, float]] = []
        eo_ints: list[tuple[float, float]] = []
        method_used = ""

        if mode in ("auto", "events") and self._events_map:
            ec_key = self.states_tab.combo_ec_event.currentData()
            eo_key = self.states_tab.combo_eo_event.currentData()
            if ec_key and eo_key and ec_key != eo_key:
                ec_ints = list(self._events_map.get(str(ec_key), []))
                eo_ints = list(self._events_map.get(str(eo_key), []))
                method_used = f"markers ({ec_key} vs {eo_key})"

        if (not ec_ints or not eo_ints) and mode in ("auto", "alpha"):
            t0 = float(self._eeg_times[0]) if self._eeg_times is not None and len(self._eeg_times) > 0 else 0.0
            ec_ints, eo_ints = auto_detect_ec_eo_from_signal(
                eeg_data=source_eeg,
                roi_data=self._roi_raw_data,
                roi_names=self._roi_names,
                sfreq=self._roi_sfreq,
                t_offset=t0,
            )
            method_used = "auto-alpha (8–13 Hz)"

        return ec_ints, eo_ints, method_used

    def _on_detect_states_clicked(self) -> None:
        ec_ints, eo_ints, method_used = self._compute_state_intervals()
        self._ec_intervals = ec_ints
        self._eo_intervals = eo_ints
        self._states_shown = bool(ec_ints or eo_ints)
        self._state_cache_key = None

        self.eeg_plot.set_state_intervals(ec_ints, eo_ints)
        self.states_tab.populate_intervals_table(ec_ints, eo_ints)
        self.states_tab.btn_clear_states.setEnabled(self._states_shown)
        self.lbl_cursor_state.setVisible(self._states_shown)
        self._update_cursor_state_badge()

        ec_sec = sum(t1 - t0 for t0, t1 in ec_ints)
        eo_sec = sum(t1 - t0 for t0, t1 in eo_ints)
        self.states_tab.lbl_state_summary.setText(
            f"[{method_used}]  ЗГ / EC: {ec_sec:.1f}s ({len(ec_ints)}) | "
            f"ОГ / EO: {eo_sec:.1f}s ({len(eo_ints)})"
        )

    def _on_clear_states_clicked(self) -> None:
        self._ec_intervals = []
        self._eo_intervals = []
        self._states_shown = False
        self._state_cache_key = None
        self.eeg_plot.clear_state_intervals()
        self.states_tab.populate_intervals_table([], [])
        self.states_tab.btn_clear_states.setEnabled(False)
        self.lbl_cursor_state.setVisible(False)
        self.states_tab.lbl_state_summary.setText(tr("state_hint_empty", self._lang))

    def _update_cursor_state_badge(self) -> None:
        if not self._states_shown:
            self.lbl_cursor_state.setVisible(False)
            return
        self.lbl_cursor_state.setVisible(True)
        state = self.eeg_plot.get_state_at_time(self._current_time)
        if state == "EC":
            self.lbl_cursor_state.setText(tr("cursor_state_ec", self._lang))
            self.lbl_cursor_state.setStyleSheet(
                "color: #ffffff; background-color: #2563eb; border-radius: 4px; font-weight: 600; padding: 3px;"
            )
        elif state == "EO":
            self.lbl_cursor_state.setText(tr("cursor_state_eo", self._lang))
            self.lbl_cursor_state.setStyleSheet(
                "color: #ffffff; background-color: #059669; border-radius: 4px; font-weight: 600; padding: 3px;"
            )
        else:
            self.lbl_cursor_state.setText(tr("cursor_state_none", self._lang))
            self.lbl_cursor_state.setStyleSheet(
                f"color: {self._theme['text_muted']}; font-weight: 500; padding: 3px;"
            )

    def _on_compare_states_clicked(self) -> None:
        if self._roi_raw_data is None:
            if self._raw_eeg is None and self._clean_eeg is None:
                return
            self._pending_state_compare = True
            self._on_run_sloreta_clicked()
            return

        if not self._ec_intervals or not self._eo_intervals:
            self._on_detect_states_clicked()
        if not self._ec_intervals or not self._eo_intervals:
            QMessageBox.warning(self, "EC / EO", tr("state_hint_empty", self._lang))
            return

        fmin, fmax = self.states_tab.combo_state_band.currentData()
        band_label = self.states_tab.combo_state_band.currentText()
        cache_key = (
            id(self._roi_raw_data),
            float(fmin),
            float(fmax),
            tuple(self._ec_intervals),
            tuple(self._eo_intervals),
            self._lang,
        )

        # Если отчёт для этих же интервалов и ритма уже рассчитан — сразу открываем окно
        if self._state_result is not None and self._state_cache_key == cache_key:
            self._open_state_report_dialog()
            return

        self._state_cache_key = cache_key
        worker = StateComparisonWorker(
            roi_data=self._roi_raw_data,
            sfreq=self._roi_sfreq,
            roi_names=self._roi_names,
            ec_intervals=self._ec_intervals,
            eo_intervals=self._eo_intervals,
            fmin=float(fmin),
            fmax=float(fmax),
            band_label=band_label,
            lang=self._lang,
            parent=self,
        )
        self._start_worker(worker, self._on_state_comparison_finished, "t-test EC vs EO...")

    def _on_state_comparison_finished(self, result: dict[str, Any]) -> None:
        self._state_result = result
        self.states_tab.btn_toggle_tmap.setEnabled(True)

        acc_str = f"{result['cv_accuracy']:.1f}%" if result["cv_accuracy"] is not None else "n/a"
        self.states_tab.lbl_state_summary.setText(
            f"<b>{result['band_label']}</b> — FDR < 0.05: {result['n_significant_fdr']}/68 | CV: {acc_str}"
        )
        self.log(f"EC vs EO t-test: FDR<0.05 = {result['n_significant_fdr']}/68, Acc = {acc_str}.")
        self._open_state_report_dialog()

    def _open_state_report_dialog(self) -> None:
        if self._state_result is None:
            return
        dlg = StateComparisonDialog(
            result=self._state_result,
            roi_names=self._roi_names,
            lang=self._lang,
            parent=self,
        )
        dlg.roi_selected.connect(self._on_roi_selected_from_list)
        dlg.show_tmap_requested.connect(self._activate_tmap_from_dialog)
        dlg.exec()

    def _activate_tmap_from_dialog(self) -> None:
        if self._state_result is None:
            return
        self.states_tab.btn_toggle_tmap.setChecked(True)

    def _on_tmap_toggled(self, checked: bool) -> None:
        self._is_tmap_mode = bool(checked) and (self._state_result is not None)
        if self._is_tmap_mode:
            if self._play_timer.isActive():
                self._play_timer.stop()
                self.btn_play.setText(tr("btn_play", self._lang))
            self._render_tmap_3d()
        else:
            source, _ = self._get_active_timeline()
            if source != "none":
                self._render_frame(self._current_frame, sync_plot=True)

    def _render_tmap_3d(self) -> None:
        if self._state_result is None:
            return
        t_vec = self._state_result["t_map_3d"]
        vmax = float(np.percentile(t_vec, 98.0))
        if vmax <= 1e-6:
            vmax = float(np.max(t_vec)) if np.max(t_vec) > 1e-6 else 1.0

        self._last_displayed_vec = t_vec
        self.lbl_time.setText(tr("time_tmap", self._lang))
        self.brain_view.update_activity(t_vec, vmax=vmax)
        self._refresh_top_rois_list(t_vec)

    # ------------------------------------------------------------------
    # Синхронизация данных и кадров
    # ------------------------------------------------------------------

    def _get_active_timeline(self) -> tuple[str, np.ndarray | None]:
        if self._roi_data is not None and self._roi_times is not None and len(self._roi_times) > 0:
            return "roi", self._roi_times
        if self._eeg_signals is not None and self._eeg_times is not None and len(self._eeg_times) > 0:
            return "eeg", self._eeg_times
        return "none", None

    def _apply_roi_dataset(
        self,
        roi_raw: np.ndarray,
        roi_names: list[str],
        times: np.ndarray,
        sfreq: float,
        source_label: str,
    ) -> None:
        self._roi_raw_data = np.asarray(roi_raw, dtype=np.float32)
        self._roi_names = list(roi_names)
        self._roi_times = np.asarray(times, dtype=np.float64)
        self._roi_sfreq = float(sfreq) if sfreq > 0 else DEFAULT_SFREQ
        self._state_cache_key = None

        self._rebuild_processed_roi()
        self.lbl_roi_status.setText(
            f"sLORETA: {source_label} ({self._roi_data.shape[0]}×{self._roi_data.shape[1]})"
        )
        self.act_save_roi.setEnabled(True)
        self.states_tab.btn_compare_states.setEnabled(True)
        self.states_tab.btn_detect_states.setEnabled(True)

    def _rebuild_processed_roi(self) -> None:
        if self._roi_raw_data is None:
            return

        if self.prep_tab.chk_zscore.isChecked():
            processed = clean_roi_matrix(self._roi_raw_data, smooth_window=5, apply_zscore=True)
        else:
            processed = clean_roi_matrix(np.abs(self._roi_raw_data), smooth_window=5, apply_zscore=False)

        self._roi_data = processed
        self._vmax_dynamic = float(np.percentile(self._roi_data, 99.2))
        if self._vmax_dynamic <= 1e-8:
            peak = float(np.max(self._roi_data))
            self._vmax_dynamic = peak if peak > 1e-8 else 1.0

        n_frames = self._roi_data.shape[1]
        if self._roi_times is None or len(self._roi_times) != n_frames:
            t_start = float(self._eeg_times[0]) if self._eeg_times is not None and len(self._eeg_times) > 0 else 0.0
            self._roi_times = t_start + np.arange(n_frames, dtype=np.float64) / self._roi_sfreq

        self.slider_time.blockSignals(True)
        self.slider_time.setRange(0, max(0, n_frames - 1))
        self._current_frame = int(np.argmin(np.abs(self._roi_times - self._current_time)))
        self.slider_time.setValue(self._current_frame)
        self.slider_time.blockSignals(False)

        self.eeg_plot.set_roi_data(self._roi_data, self._roi_names, self._roi_times)

        if self._is_tmap_mode and self._state_result is not None:
            self._render_tmap_3d()
        elif self._is_average_mode:
            self._render_average_map()
        else:
            self._render_frame(self._current_frame, sync_plot=True)

    def _render_frame(
        self,
        frame_idx: int,
        sync_plot: bool = True,
        exact_time: float | None = None,
    ) -> None:
        source, times = self._get_active_timeline()
        if source == "none" or times is None:
            return

        n_frames = len(times)
        idx = int(np.clip(frame_idx, 0, max(0, n_frames - 1)))
        self._current_frame = idx
        self._current_time = float(exact_time) if exact_time is not None else float(times[idx])

        if source == "roi" and self._roi_data is not None and not self._is_tmap_mode:
            vec = self._roi_data[:, idx]
            self._last_displayed_vec = vec
            self.brain_view.update_activity(vec, vmax=self._vmax_dynamic)
            self._refresh_top_rois_list(vec)

        self.slider_time.blockSignals(True)
        self.slider_time.setValue(idx)
        self.slider_time.blockSignals(False)

        if not self._is_tmap_mode:
            self.lbl_time.setText(
                tr("time_label", self._lang, t=self._current_time, cur=idx + 1, tot=n_frames)
            )

        if sync_plot:
            self.eeg_plot.set_current_time(self._current_time)

        if self._states_shown:
            self._update_cursor_state_badge()
        self._refresh_top_electrodes_list(center_time=self._current_time, full_record=False)

    def _render_average_map(self) -> None:
        self.lbl_time.setText(tr("time_avg", self._lang))
        self._refresh_top_electrodes_list(center_time=None, full_record=True)

        if self._roi_data is None:
            return

        avg_vec = np.sqrt(np.mean(np.square(self._roi_data), axis=1)).astype(np.float32)
        avg_vmax = float(np.percentile(avg_vec, 98.0))
        if avg_vmax <= 1e-8:
            peak = float(np.max(avg_vec))
            avg_vmax = peak if peak > 1e-8 else 1.0

        self._last_displayed_vec = avg_vec
        self.brain_view.update_activity(avg_vec, vmax=avg_vmax)
        self._refresh_top_rois_list(avg_vec)

    def _refresh_top_rois_list(self, values_68: np.ndarray) -> None:
        lst = self.view_tab.list_top_rois
        lst.blockSignals(True)
        top_indices = np.argsort(values_68)[::-1][:5]

        while lst.count() > len(top_indices):
            lst.takeItem(lst.count() - 1)

        for rank, idx in enumerate(top_indices):
            raw_name = self._roi_names[idx] if idx < len(self._roi_names) else f"ROI {idx + 1}"
            title = translate_roi_name(raw_name, lang=self._lang, include_raw=False)
            prefix = "t=" if self._is_tmap_mode else ""
            text = f"{rank + 1}. {title}  [{prefix}{values_68[idx]:.2f}]"
            if rank < lst.count():
                item = lst.item(rank)
                item.setText(text)
            else:
                item = QListWidgetItem(text)
                lst.addItem(item)
            item.setData(Qt.ItemDataRole.UserRole, int(idx))
            item.setSelected(self._selected_roi_idx == int(idx))

        lst.blockSignals(False)

    def _refresh_top_electrodes_list(self, center_time: float | None, full_record: bool = False) -> None:
        lst = self.view_tab.list_top_elecs
        if self._eeg_signals is None or self._eeg_times is None or len(self._eeg_ch_names) == 0:
            lst.clear()
            lst.addItem(tr("no_eeg_channels", self._lang))
            return

        if full_record or center_time is None or len(self._eeg_times) < 2:
            rms_uv = np.sqrt(np.mean(np.square(self._eeg_signals), axis=1)) * 1e6
        else:
            mask = np.abs(self._eeg_times - center_time) <= 0.10
            if not np.any(mask):
                nearest = int(np.argmin(np.abs(self._eeg_times - center_time)))
                segment = self._eeg_signals[:, nearest : nearest + 1]
            else:
                segment = self._eeg_signals[:, mask]
            rms_uv = np.sqrt(np.mean(np.square(segment), axis=1)) * 1e6

        top_k = min(5, len(self._eeg_ch_names))
        top_idx = np.argsort(rms_uv)[::-1][:top_k]

        while lst.count() > top_k:
            lst.takeItem(lst.count() - 1)

        unit = "uV" if self._lang == "en" else "мкВ"
        for rank, ch_idx in enumerate(top_idx):
            ch_name = self._eeg_ch_names[ch_idx]
            text = f"{rank + 1}. {ch_name:<8}  {rms_uv[ch_idx]:.1f} {unit}"
            if rank < lst.count():
                lst.item(rank).setText(text)
            else:
                lst.addItem(text)

    # ------------------------------------------------------------------
    # Воспроизведение в реальном времени
    # ------------------------------------------------------------------

    def _exit_static_map_modes(self) -> None:
        if self._is_tmap_mode:
            self.states_tab.btn_toggle_tmap.blockSignals(True)
            self.states_tab.btn_toggle_tmap.setChecked(False)
            self.states_tab.btn_toggle_tmap.blockSignals(False)
            self._is_tmap_mode = False
        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False

    def _toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
            return

        source, times = self._get_active_timeline()
        if source == "none" or times is None or len(times) <= 1:
            return

        self._flush_pending_render()
        self._exit_static_map_modes()

        t_min, t_max = float(times[0]), float(times[-1])
        if self._current_time >= t_max - 1e-3:
            self._current_time = t_min
            self._current_frame = 0

        self.btn_play.setText(tr("btn_pause", self._lang))
        self._play_timer.start()

    def _on_play_tick(self) -> None:
        source, times = self._get_active_timeline()
        if source == "none" or times is None or len(times) <= 1:
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
            return

        speed = float(self.combo_speed.currentData() or 1.0)
        dt_sec = (PLAY_TICK_MS / 1000.0) * speed

        t_min = float(times[0])
        t_max = float(times[-1])
        next_time = self._current_time + dt_sec
        if next_time > t_max:
            next_time = t_min

        target_idx = int(np.argmin(np.abs(times - next_time)))
        self._render_frame(target_idx, sync_plot=True, exact_time=next_time)

    def _schedule_drag_render(self, frame_idx: int, sync_plot: bool) -> None:
        self._pending_render = (frame_idx, sync_plot)
        if not self._drag_render_timer.isActive():
            self._drag_render_timer.start()

    def _flush_pending_render(self) -> None:
        if self._pending_render is not None:
            frame_idx, sync_plot = self._pending_render
            self._pending_render = None
            self._render_frame(frame_idx, sync_plot=sync_plot)

    def _step_single_frame(self, delta: int) -> None:
        source, times = self._get_active_timeline()
        if source == "none" or times is None or len(times) == 0:
            return
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
        self._exit_static_map_modes()
        target = int(np.clip(self._current_frame + delta, 0, len(times) - 1))
        self._render_frame(target, sync_plot=True)

    def _on_slider_frame_changed(self, frame_idx: int) -> None:
        self._exit_static_map_modes()
        self._current_frame = int(frame_idx)
        self._schedule_drag_render(frame_idx, sync_plot=True)

    def _on_plot_time_changed(self, time_sec: float) -> None:
        self._exit_static_map_modes()
        self._current_time = float(time_sec)
        source, times = self._get_active_timeline()
        if source != "none" and times is not None and len(times) > 0:
            frame_idx = int(np.argmin(np.abs(times - time_sec)))
            self._current_frame = frame_idx
            self.slider_time.blockSignals(True)
            self.slider_time.setValue(frame_idx)
            self.slider_time.blockSignals(False)
            self._schedule_drag_render(frame_idx, sync_plot=False)

    def _on_average_toggled(self, checked: bool) -> None:
        self._is_average_mode = bool(checked)
        if checked:
            if self._play_timer.isActive():
                self._play_timer.stop()
                self.btn_play.setText(tr("btn_play", self._lang))
            if self._is_tmap_mode:
                self.states_tab.btn_toggle_tmap.blockSignals(True)
                self.states_tab.btn_toggle_tmap.setChecked(False)
                self.states_tab.btn_toggle_tmap.blockSignals(False)
                self._is_tmap_mode = False
            self._render_average_map()
        else:
            source, _ = self._get_active_timeline()
            if source != "none":
                self._render_frame(self._current_frame, sync_plot=True)

    # ------------------------------------------------------------------
    # Загрузка файлов, очистка, расчёт sLORETA
    # ------------------------------------------------------------------

    def _start_worker(self, worker, on_success, status_text: str) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            return
        self._active_worker = worker
        self._set_busy(True, status_text)
        worker.progress.connect(self.log)
        worker.finished_ok.connect(on_success)
        worker.error.connect(self._on_worker_error)
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _on_worker_error(self, err_msg: str) -> None:
        self._pending_state_compare = False
        self.log(f"Error: {err_msg}")
        QMessageBox.critical(self, "Error", err_msg)

    def _on_worker_finished(self) -> None:
        self._set_busy(False, tr("status_ready", self._lang))
        self._active_worker = None
        if self._pending_state_compare and self._roi_raw_data is not None:
            self._pending_state_compare = False
            self._on_compare_states_clicked()

    def _on_load_eeg_clicked(self) -> None:
        start_dir = "data/raw" if Path("data/raw").exists() else ""
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            tr("tb_open_eeg", self._lang),
            start_dir,
            "EEG files (*.set *.edf *.bdf *.fif *.vhdr);;All files (*.*)",
        )
        if not path_str:
            return
        worker = LoadEEGWorker(path_str, max_preview_channels=10, parent=self)
        self._start_worker(worker, self._on_eeg_loaded, "Loading EEG...")

    def _on_eeg_loaded(self, payload: dict) -> None:
        path: Path = payload["path"]
        eeg_data = payload["eeg_data"]

        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))

        self._raw_eeg = eeg_data
        self._clean_eeg = None
        self._eeg_file_path = path
        self._eeg_signals = payload["signals"]
        self._eeg_ch_names = payload["ch_names"]
        self._eeg_times = payload["times"]
        self._current_frame = 0
        self._current_time = float(self._eeg_times[0]) if len(self._eeg_times) > 0 else 0.0

        self._ec_intervals = []
        self._eo_intervals = []
        self._states_shown = False
        self.lbl_cursor_state.setVisible(False)

        self._clear_roi_state()
        self.eeg_plot.clear_data()

        self.lbl_eeg_status.setText(
            f"EEG: {path.name} ({payload['data_type']}, {payload['sfreq']:.0f} Hz, {payload['duration_sec']:.1f} s)"
        )
        self.btn_run_sloreta.setEnabled(True)
        self.states_tab.btn_compare_states.setEnabled(True)
        self.states_tab.btn_detect_states.setEnabled(True)
        self.states_tab.btn_clear_states.setEnabled(False)
        self.states_tab.populate_intervals_table([], [])
        self.states_tab.lbl_state_summary.setText(tr("state_hint_empty", self._lang))

        self.brain_view.update_electrodes(
            ch_names=list(eeg_data.ch_names),
            montage=eeg_data.get_montage(),
        )
        self.eeg_plot.set_eeg_data(self._eeg_signals, self._eeg_ch_names, self._eeg_times)
        self.eeg_plot.set_current_time(self._current_time)

        self._events_map = extract_events_summary(eeg_data)
        self._populate_event_combos()

        n_samples = len(self._eeg_times)
        self.slider_time.blockSignals(True)
        self.slider_time.setRange(0, max(0, n_samples - 1))
        self.slider_time.setValue(0)
        self.slider_time.blockSignals(False)
        self.lbl_time.setText(
            tr("time_label", self._lang, t=self._current_time, cur=1, tot=n_samples)
        )
        self._refresh_top_electrodes_list(self._current_time, full_record=self._is_average_mode)

        ev_list = ", ".join(self._events_map.keys()) if self._events_map else "none"
        self.log(f"EEG '{path.name}' ({len(eeg_data.ch_names)} ch, events: {ev_list}).")

    def _on_load_roi_clicked(self) -> None:
        start_dir = "data/processed" if Path("data/processed").exists() else ""
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            tr("tb_open_npy", self._lang),
            start_dir,
            "NumPy arrays (*.npy)",
        )
        if not path_str:
            return
        worker = LoadROIWorker(path_str, parent=self)
        self._start_worker(worker, self._on_roi_loaded, "Loading ROI...")

    def _on_roi_loaded(self, payload: dict) -> None:
        path: Path = payload["path"]
        roi_arr: np.ndarray = payload["roi_data"]
        self._roi_file_path = path

        n_frames = roi_arr.shape[1]
        if (
            self._eeg_times is not None
            and len(self._eeg_times) > 1
            and self._eeg_file_path is not None
            and self._eeg_file_path.stem in path.stem
        ):
            t_start = float(self._eeg_times[0])
            t_end = float(self._eeg_times[-1])
            times = np.linspace(t_start, t_end, n_frames, dtype=np.float64)
            sfreq = (n_frames - 1) / max(1e-6, t_end - t_start)
        else:
            t_start = float(self._eeg_times[0]) if self._eeg_times is not None and len(self._eeg_times) > 0 else 0.0
            sfreq = self._roi_sfreq if self._roi_sfreq > 0 else DEFAULT_SFREQ
            times = t_start + np.arange(n_frames, dtype=np.float64) / sfreq

        self._apply_roi_dataset(roi_arr, self.brain_view.roi_names, times, sfreq, path.name)
        self.log(f"ROI '{path.name}' {roi_arr.shape}.")

    def _on_clean_clicked(self) -> None:
        if self._raw_eeg is not None:
            worker = PreprocessWorker(
                eeg_data=self._raw_eeg,
                l_freq=float(self.prep_tab.spin_lfreq.value()),
                h_freq=float(self.prep_tab.spin_hfreq.value()),
                notch_freq=50.0 if self.prep_tab.chk_notch.isChecked() else None,
                use_car=bool(self.prep_tab.chk_car.isChecked()),
                use_ica=bool(self.prep_tab.chk_ica.isChecked()),
                parent=self,
            )
            self._start_worker(worker, self._on_eeg_cleaned, "Preprocessing EEG...")
            return

        if self._roi_raw_data is not None:
            self._rebuild_processed_roi()

    def _on_eeg_cleaned(self, payload: dict) -> None:
        self._clean_eeg = payload["eeg_data"]
        self._eeg_signals = payload["signals"]
        self._eeg_ch_names = payload["ch_names"]
        self._eeg_times = payload["times"]
        report: dict = payload["report"]

        self.eeg_plot.set_eeg_data(self._eeg_signals, self._eeg_ch_names, self._eeg_times)
        if self._states_shown:
            self._on_detect_states_clicked()
        self._refresh_top_electrodes_list(self._current_time, full_record=self._is_average_mode)

        self.log(f"Cleaned (RMS: {report['rms_before']:.2e} → {report['rms_after']:.2e}).")
        if self._roi_raw_data is not None:
            self._rebuild_processed_roi()

    def _on_run_sloreta_clicked(self) -> None:
        source_eeg = self._clean_eeg if self._clean_eeg is not None else self._raw_eeg
        if source_eeg is None:
            return
        worker = SloretaWorker(
            eeg_data=source_eeg,
            snr=3.0,
            target_sfreq=DEFAULT_SFREQ,
            chunk_sec=2.0,
            subjects_dir=self._subjects_dir,
            parent=self,
        )
        self._start_worker(worker, self._on_sloreta_finished, "sLORETA (68 ROIs)...")

    def _on_sloreta_finished(self, result: dict) -> None:
        roi_data: np.ndarray = result["roi_data"]
        roi_names: list[str] = result["roi_names"]
        sfreq: float = float(result["sfreq"])
        t_start = float(self._eeg_times[0]) if self._eeg_times is not None and len(self._eeg_times) > 0 else 0.0
        times = t_start + np.arange(roi_data.shape[1], dtype=np.float64) / sfreq

        stem = self._eeg_file_path.stem if self._eeg_file_path is not None else "recording"
        self._apply_roi_dataset(roi_data, roi_names, times, sfreq, f"sLORETA ({stem})")
        self.log(f"sLORETA ready: {roi_data.shape}.")

    def _on_save_roi_clicked(self) -> None:
        if self._roi_data is None:
            return
        out_dir = Path("data/processed")
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = self._eeg_file_path.stem if self._eeg_file_path is not None else "sloreta_68roi"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            tr("tb_save_npy", self._lang),
            str(out_dir / f"{stem}_sloreta_68roi.npy"),
            "NumPy arrays (*.npy)",
        )
        if save_path:
            np.save(save_path, self._roi_data)
            self.log(f"Saved: {Path(save_path).name}")

    def _on_clear_all_clicked(self) -> None:
        self._reset_scene_to_empty(tr("status_ready", self._lang))

    def _on_zscore_toggled(self, _: bool) -> None:
        if self._roi_raw_data is not None:
            self._rebuild_processed_roi()

    def _on_hemispheres_toggled(self, _: bool) -> None:
        self.brain_view.set_hemispheres_visible(
            left=self.view_tab.chk_lh.isChecked(),
            right=self.view_tab.chk_rh.isChecked(),
        )

    def _on_cmap_changed(self) -> None:
        self.brain_view.set_colormap(str(self.view_tab.combo_cmap.currentData() or "inferno"))

    def _on_threshold_changed(self, value: int) -> None:
        self.view_tab.lbl_thresh.setText(tr("lbl_thresh", self._lang, val=value))
        self.brain_view.set_threshold(value / 100.0)

    def _on_roi_selected_from_list(self, roi_idx: int) -> None:
        self._selected_roi_idx = int(roi_idx)
        self.brain_view.highlight_roi(self._selected_roi_idx)
        self.eeg_plot.set_selected_roi(self._selected_roi_idx)

    def _on_brain_roi_clicked(self, roi_idx: int, raw_name: str) -> None:
        self._selected_roi_idx = int(roi_idx)
        self.eeg_plot.set_selected_roi(self._selected_roi_idx)
        if self._last_displayed_vec is not None:
            self._refresh_top_rois_list(self._last_displayed_vec)
        self.log(translate_roi_name(raw_name, lang=self._lang, include_raw=True))

    def closeEvent(self, event) -> None:
        self._play_timer.stop()
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.requestInterruption()
            self._active_worker.wait(1500)
        self.brain_view.cleanup()
        super().closeEvent(event)
