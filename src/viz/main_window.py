from __future__ import annotations

from pathlib import Path
from typing import Any
import uuid

import mne
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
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
from src.viz.dialogs.algorithm_report_dialog import AlgorithmReportDialog
from src.viz.dialogs.diagnostics_dialog import DiagnosticsReportDialog
from src.viz.dialogs.group_report_dialog import GroupComparisonDialog
from src.viz.dialogs.state_report_dialog import StateComparisonDialog
from src.viz.eeg_plot_widget import EEGPlotWidget
from src.viz.i18n import tr, translate_roi_name
from src.viz.session_panel import SessionPanelWidget
from src.viz.tabs.diagnostics_tab import DiagnosticsTab
from src.viz.tabs.graphs_tab import GraphsTab
from src.viz.tabs.preprocess_tab import PreprocessTab
from src.viz.tabs.states_tab import StatesTab
from src.viz.tabs.view_tab import ViewTab
from src.viz.themes import DARK_THEME, LIGHT_THEME, build_qt_stylesheet, configure_pyqtgraph
from src.viz.workers import (
    BatchProcessSessionWorker,
    BuildDynamicDatasetWorker,
    DiagnosticsWorker,
    GraphAnalysisWorker,
    GroupComparisonWorker,
    LoadEEGWorker,
    LoadMultipleEEGWorker,
    LoadMultipleROIWorker,
    LoadROIWorker,
    PreprocessWorker,
    SessionMultiDiagnosticsWorker,
    SingleAlgorithmWorker,
    SloretaWorker,
    StateComparisonWorker,
    TrainModelWorker,
)

STATIC_SCALP_OPACITY = 0.15
PLAY_TICK_MS = 40


class UpwardComboBox(QComboBox):
    """Выпадающий список, который всегда раскрывается вверх над кнопкой."""

    def showPopup(self) -> None:
        super().showPopup()
        popup = self.view().window()
        if popup is not None:
            popup_h = popup.height()
            top_left = self.mapToGlobal(QPoint(0, -popup_h))
            popup.move(top_left.x(), max(0, top_left.y()))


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

        self._algo_result: dict[str, Any] | None = None
        self._is_algo_map_mode: bool = False

        self._session_items: list[dict[str, Any]] = []
        self._active_session_id: str | None = None
        self._group_result: dict[str, Any] | None = None
        self._is_group_tmap_mode: bool = False

        self._graph_result: dict[str, Any] | None = None
        self._is_graph_mode: bool = False
        self._last_dyn_graph_idx: int = -1
        self._diag_payload: dict[str, Any] | None = None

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
        self.act_load_multi_eeg = QAction(self)
        self.act_load_roi = QAction(self)
        self.act_load_multi_roi = QAction(self)
        self.act_save_roi = QAction(self)
        self.act_save_roi.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save_roi.setEnabled(False)
        self.act_clear_all = QAction(self)

        self.file_menu.addAction(self.act_load_eeg)
        self.file_menu.addAction(self.act_load_multi_eeg)
        self.file_menu.addAction(self.act_load_roi)
        self.file_menu.addAction(self.act_load_multi_roi)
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
        left_panel.setMinimumWidth(260)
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
        self.graphs_tab = GraphsTab()
        self.diag_tab = DiagnosticsTab()

        self.tabs.addTab(self.view_tab, "")
        self.tabs.addTab(self.prep_tab, "")
        self.tabs.addTab(self.states_tab, "")
        self.tabs.addTab(self.graphs_tab, "")
        self.tabs.addTab(self.diag_tab, "")

        # Круглые стрелочки строго по бокам: [<] [вкладки] [>]
        self.btn_tab_left = QToolButton()
        self.btn_tab_right = QToolButton()
        self.btn_tab_left.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_right.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_left.clicked.connect(lambda: self._step_tab(-1))
        self.btn_tab_right.clicked.connect(lambda: self._step_tab(1))
        self.tabs.setCornerWidget(self.btn_tab_left, Qt.Corner.TopLeftCorner)
        self.tabs.setCornerWidget(self.btn_tab_right, Qt.Corner.TopRightCorner)
        self.tabs.currentChanged.connect(self._update_tab_nav_buttons)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(55)

        self.session_panel = SessionPanelWidget()

        self.left_splitter = QSplitter(Qt.Orientation.Vertical)
        self.left_splitter.setChildrenCollapsible(False)
        self.left_splitter.setHandleWidth(6)
        self.left_splitter.addWidget(self.session_panel)
        self.left_splitter.addWidget(self.tabs)
        self.left_splitter.addWidget(self.log_box)
        self.left_splitter.setSizes([140, 520, 90])
        left_layout.addWidget(self.left_splitter, stretch=1)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)
        self.main_splitter.addWidget(left_panel)

        center_panel = QWidget()
        center_panel.setMinimumWidth(340)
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

        self.combo_speed = UpwardComboBox()
        for label, mult in (
            ("0.25×", 0.25),
            ("0.5×", 0.5),
            ("1.0×", 1.0),
            ("2.0×", 2.0),
            ("4.0×", 4.0),
            ("8.0×", 8.0),
            ("16×", 16.0),
            ("32×", 32.0),
        ):
            self.combo_speed.addItem(label, mult)
        self.combo_speed.setCurrentIndex(2)
        self.combo_speed.setFixedWidth(72)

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

        self.main_splitter.addWidget(center_panel)

        self.eeg_plot = EEGPlotWidget()
        self.eeg_plot.setMinimumWidth(240)
        self.main_splitter.addWidget(self.eeg_plot)
        self.main_splitter.setSizes([385, 700, 460])

        root_layout.addWidget(self.main_splitter, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)

    def _connect_signals(self) -> None:
        self.act_load_eeg.triggered.connect(self._on_load_eeg_clicked)
        self.act_load_multi_eeg.triggered.connect(self._on_load_multi_eeg_clicked)
        self.act_load_roi.triggered.connect(self._on_load_roi_clicked)
        self.act_load_multi_roi.triggered.connect(self._on_load_multi_roi_clicked)
        self.act_save_roi.triggered.connect(self._on_save_roi_clicked)
        self.act_clear_all.triggered.connect(self._on_clear_all_clicked)
        self.btn_run_sloreta.clicked.connect(self._on_run_sloreta_clicked)

        # Панель сессии (мультизагрузка и групповой анализ)
        self.session_panel.add_eeg_requested.connect(self._on_load_multi_eeg_clicked)
        self.session_panel.recording_activated.connect(self._on_session_item_activated)
        self.session_panel.remove_selected_requested.connect(self._on_session_item_removed)
        self.session_panel.batch_process_requested.connect(self._on_batch_process_clicked)
        self.session_panel.group_compare_requested.connect(self._on_group_compare_clicked)
        self.session_panel.selection_changed.connect(self._sync_diag_session_list)

        self.btn_theme.clicked.connect(self._toggle_theme)
        self.btn_lang.clicked.connect(self._toggle_language)

        # Вкладка Обзор и 3D
        self.view_tab.chk_scalp.toggled.connect(self.brain_view.set_scalp_visible)
        self.view_tab.chk_electrodes.toggled.connect(self.brain_view.set_electrodes_visible)
        self.view_tab.chk_elec_labels.toggled.connect(self.brain_view.set_electrode_labels_visible)
        self.view_tab.chk_conn_edges.toggled.connect(self.brain_view.set_edges_visible)
        self.view_tab.chk_lh.toggled.connect(self._on_hemispheres_toggled)
        self.view_tab.chk_rh.toggled.connect(self._on_hemispheres_toggled)
        self.view_tab.combo_cmap.currentIndexChanged.connect(self._on_cmap_changed)
        self.view_tab.slider_thresh.valueChanged.connect(self._on_threshold_changed)
        self.view_tab.slider_cortex_opacity.valueChanged.connect(self._on_cortex_opacity_changed)
        self.view_tab.roi_selected.connect(self._on_roi_selected_from_list)

        # Вкладка Обработка
        self.prep_tab.btn_clean.clicked.connect(self._on_clean_clicked)
        self.prep_tab.chk_zscore.toggled.connect(self._on_zscore_toggled)

        # Вкладка Состояния и алгоритмы
        self.states_tab.btn_detect_states.clicked.connect(self._on_detect_states_clicked)
        self.states_tab.btn_clear_states.clicked.connect(self._on_clear_states_clicked)
        self.states_tab.interval_selected.connect(self.eeg_plot.focus_interval)
        self.states_tab.btn_run_algorithm.clicked.connect(self._on_run_algorithm_clicked)
        self.states_tab.btn_compare_states.clicked.connect(self._on_compare_states_clicked)
        self.graphs_tab.btn_build_graph.setToolTip(
            "Сначала рассчитайте sLORETA (68 зон) или загрузите .npy"
        )

        # Вкладка Графы связности
        self.graphs_tab.btn_build_graph.clicked.connect(self._on_build_graph_clicked)
        self.graphs_tab.btn_clear_graph.clicked.connect(self._on_clear_graph_clicked)
        self.graphs_tab.edge_selected.connect(self._on_graph_edge_selected)
        self.graphs_tab.dynamic_sync_toggled.connect(self._on_dynamic_sync_toggled)
        self.graphs_tab.top_edges_changed.connect(self._on_graph_top_edges_changed)
        self.graphs_tab.btn_rebuild_npz.clicked.connect(self._on_rebuild_npz_clicked)

        # Вкладка Диагностика и ИИ
        self.diag_tab.btn_run_diag.clicked.connect(self._on_run_diagnostics_clicked)
        self.diag_tab.btn_train_model.clicked.connect(self._on_train_model_clicked)
        self.diag_tab.reopen_report_requested.connect(self._open_diagnostics_dialog)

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
            dis_bg = "#334155" if theme.get("name") == "dark" else "#e2e8f0"
            dis_fg = "#64748b" if theme.get("name") == "dark" else "#94a3b8"
            dis_bd = "#475569" if theme.get("name") == "dark" else "#cbd5e1"
            extra_css = (
                f"\nQPushButton[accent=\"true\"]:disabled {{"
                f" background-color: {dis_bg}; color: {dis_fg}; border: 1px solid {dis_bd}; }}"
            )
            app.setStyleSheet(build_qt_stylesheet(theme) + extra_css)
        self.brain_view.set_theme(theme)
        self.eeg_plot.set_theme(theme)
        self._style_tab_scroll_buttons()
        self._update_theme_button_text()

    def _make_tab_arrow_icon(self, direction: str, is_dark: bool) -> QIcon:
        """Рисует векторный кружок со стрелкой влево/вправо для прокрутки вкладок."""
        icon = QIcon()
        if is_dark:
            palettes = {
                QIcon.Mode.Normal: ("#1e293b", "#475569", "#e2e8f0"),
                QIcon.Mode.Active: ("#0284c7", "#38bdf8", "#ffffff"),
                QIcon.Mode.Disabled: ("#0f172a", "#334155", "#475569"),
            }
        else:
            palettes = {
                QIcon.Mode.Normal: ("#f1f5f9", "#cbd5e1", "#334155"),
                QIcon.Mode.Active: ("#0284c7", "#0284c7", "#ffffff"),
                QIcon.Mode.Disabled: ("#f8fafc", "#e2e8f0", "#cbd5e1"),
            }

        for mode, (bg_hex, border_hex, arrow_hex) in palettes.items():
            pm = QPixmap(44, 44)
            pm.setDevicePixelRatio(2.0)
            pm.fill(Qt.GlobalColor.transparent)

            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            p.setBrush(QColor(bg_hex))
            p.setPen(QPen(QColor(border_hex), 1.2))
            p.drawEllipse(QPointF(11.0, 11.0), 9.2, 9.2)

            pen_arrow = QPen(QColor(arrow_hex), 1.9)
            pen_arrow.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen_arrow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen_arrow)

            if direction == "left":
                p1, p2, p3 = QPointF(12.6, 7.2), QPointF(8.4, 11.0), QPointF(12.6, 14.8)
            else:
                p1, p2, p3 = QPointF(9.4, 7.2), QPointF(13.6, 11.0), QPointF(9.4, 14.8)
            p.drawLine(p1, p2)
            p.drawLine(p2, p3)
            p.end()

            icon.addPixmap(pm, mode, QIcon.State.Off)

        return icon

    def _step_tab(self, delta: int) -> None:
        count = self.tabs.count()
        if count <= 0:
            return
        target = int(np.clip(self.tabs.currentIndex() + delta, 0, count - 1))
        self.tabs.setCurrentIndex(target)
        self._update_tab_nav_buttons()

    def _update_tab_nav_buttons(self, _index: int = -1) -> None:
        idx = self.tabs.currentIndex()
        count = self.tabs.count()
        self.btn_tab_left.setEnabled(idx > 0)
        self.btn_tab_right.setEnabled(0 <= idx < count - 1)

    def _style_tab_scroll_buttons(self) -> None:
        tab_bar = self.tabs.tabBar()
        tab_bar.setUsesScrollButtons(True)
        tab_bar.setElideMode(Qt.TextElideMode.ElideNone)
        tab_bar.setStyleSheet("QTabBar::scroller { width: 0px; }")
        for native_btn in tab_bar.findChildren(QToolButton):
            native_btn.setVisible(False)
            native_btn.setFixedSize(0, 0)

        is_dark = self._theme.get("name") == "dark"
        btn_css = (
            "QToolButton { border: none; background: transparent; padding: 2px 3px; margin: 0px; }"
        )
        for btn, direction in ((self.btn_tab_left, "left"), (self.btn_tab_right, "right")):
            btn.setIcon(self._make_tab_arrow_icon(direction, is_dark))
            btn.setIconSize(QSize(22, 22))
            btn.setStyleSheet(btn_css)
        self._update_tab_nav_buttons()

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
        self.act_load_multi_eeg.setText(tr("tb_open_multi_eeg", lang))
        self.act_load_roi.setText(tr("tb_open_npy", lang))
        self.act_load_multi_roi.setText(tr("tb_open_multi_npy", lang))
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
        self.tabs.setTabText(3, tr("tab_graphs", lang))
        self.tabs.setTabText(4, tr("tab_diag", lang))

        self.session_panel.retranslate(lang)
        self.session_panel.refresh_items(self._session_items, self._active_session_id)
        self.view_tab.retranslate(lang)
        self.prep_tab.retranslate(lang)
        self.states_tab.retranslate(lang)
        self.graphs_tab.retranslate(lang)
        self.diag_tab.retranslate(lang)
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
        self.act_load_multi_eeg.setEnabled(not busy)
        self.act_load_roi.setEnabled(not busy)
        self.act_load_multi_roi.setEnabled(not busy)
        self.act_clear_all.setEnabled(not busy)
        self.session_panel.set_busy(busy, self._session_items)
        self.act_save_roi.setEnabled(not busy and self._roi_data is not None)
        self.prep_tab.btn_clean.setEnabled(not busy)
        has_eeg = self._raw_eeg is not None or self._clean_eeg is not None
        self.btn_run_sloreta.setEnabled(not busy and has_eeg)
        self.states_tab.btn_run_algorithm.setEnabled(not busy and self._roi_raw_data is not None)
        self.states_tab.btn_compare_states.setEnabled(
            not busy and (has_eeg or self._roi_raw_data is not None)
        )
        self.graphs_tab.btn_build_graph.setEnabled(not busy and self._roi_raw_data is not None)
        self.graphs_tab.btn_rebuild_npz.setEnabled(not busy)
        self.diag_tab.btn_run_diag.setEnabled(not busy)
        self.diag_tab.btn_train_model.setEnabled(not busy)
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
        self._algo_result = None
        self._is_algo_map_mode = False
        self._is_group_tmap_mode = False
        self._graph_result = None
        self._is_graph_mode = False
        self._last_dyn_graph_idx = -1

        self.act_save_roi.setEnabled(False)
        self.states_tab.btn_run_algorithm.setEnabled(False)
        self.states_tab.lbl_algo_summary.setText("")
        self.graphs_tab.btn_build_graph.setEnabled(False)
        self.graphs_tab.btn_clear_graph.setEnabled(False)
        self.graphs_tab.clear_dynamic_controls()
        self.lbl_roi_status.setText(tr("roi_not_loaded", self._lang))
        self.view_tab.list_top_rois.clear()
        self.brain_view.clear_connectivity_graph()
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
    # Разметка ЗГ / ОГ и сравнение состояний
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
        self._sync_active_to_session()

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

        fmin, fmax = self.states_tab.combo_compare_band.currentData()
        band_label = self.states_tab.combo_compare_band.currentText()
        cache_key = (
            id(self._roi_raw_data),
            "power",
            float(fmin),
            float(fmax),
            tuple(self._ec_intervals),
            tuple(self._eo_intervals),
            self._lang,
        )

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
            algorithm="power",
            lang=self._lang,
            parent=self,
        )
        self._start_worker(worker, self._on_state_comparison_finished, "Сравнение ЗГ/ОГ (t-тест, FDR)...")

    def _on_state_comparison_finished(self, result: dict[str, Any]) -> None:
        self._state_result = result

        acc_str = f"{result['cv_accuracy']:.1f}%" if result["cv_accuracy"] is not None else "n/a"
        self.states_tab.lbl_state_summary.setText(
            f"<b>{result['band_label']}</b> — FDR < 0.05: {result['n_significant_fdr']}/68 | CV: {acc_str}"
        )
        self.log(f"EC vs EO t-test: FDR<0.05 = {result['n_significant_fdr']}/68, Acc = {acc_str}.")
        if self._is_tmap_mode:
            self._render_tmap_3d()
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
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False
        self._is_graph_mode = False
        self._is_algo_map_mode = False
        self._is_group_tmap_mode = False
        self._is_tmap_mode = True
        self._render_tmap_3d()

    def _render_tmap_3d(self) -> None:
        if self._state_result is None:
            return
        t_vec = np.array(self._state_result["t_map_3d"], dtype=np.float32, copy=True)
        vmax = float(np.percentile(t_vec, 98.0))
        if vmax <= 1e-6:
            vmax = float(np.max(t_vec)) if np.max(t_vec) > 1e-6 else 1.0

        self._last_displayed_vec = t_vec
        self.lbl_time.setText(tr("time_tmap", self._lang))
        self.brain_view.update_activity(t_vec, vmax=vmax)
        self.brain_view.update()
        self._refresh_top_rois_list(t_vec)

    def _on_run_algorithm_clicked(self) -> None:
        if self._roi_raw_data is None:
            return
        algo_id = str(self.states_tab.combo_algorithm.currentData() or "power")
        seg_code = str(self.states_tab.combo_algo_segment.currentData() or "all")
        seg_label = self.states_tab.combo_algo_segment.currentText()
        intervals = self._resolve_segment_intervals(seg_code)
        if seg_code in ("ec", "eo") and not intervals:
            QMessageBox.warning(
                self,
                "Алгоритм анализа",
                f"Не найдены интервалы для сегмента '{seg_code.upper()}'. Выполните разметку или выберите «Вся запись».",
            )
            return

        fmin, fmax = self.states_tab.combo_state_band.currentData()
        band_label = self.states_tab.combo_state_band.currentText()
        worker = SingleAlgorithmWorker(
            roi_data=self._roi_raw_data,
            sfreq=self._roi_sfreq,
            roi_names=self._roi_names,
            algorithm=algo_id,
            intervals=intervals,
            fmin=float(fmin),
            fmax=float(fmax),
            band_label=band_label,
            segment_label=seg_label,
            lang=self._lang,
            parent=self,
        )
        self._start_worker(worker, self._on_algorithm_finished, f"Расчёт алгоритма ({algo_id})...")

    def _on_algorithm_finished(self, result: dict[str, Any]) -> None:
        self._algo_result = result
        self.states_tab.lbl_algo_summary.setText(
            f"<b>{result['algo_label']}</b> ({result['segment_label']}, окон={result['n_windows']}) — готово"
        )
        self.log(f"Алгоритм {result['algorithm']} рассчитан ({result['segment_label']}).")
        self._open_algorithm_report_dialog()

    def _open_algorithm_report_dialog(self) -> None:
        if self._algo_result is None:
            return
        dlg = AlgorithmReportDialog(self._algo_result, lang=self._lang, parent=self)
        dlg.roi_selected.connect(self._on_roi_selected_from_list)
        dlg.show_map_requested.connect(self._activate_algo_map_from_dialog)
        dlg.exec()

    def _activate_algo_map_from_dialog(self) -> None:
        if self._algo_result is None:
            return
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False
        self._is_tmap_mode = False
        self._is_group_tmap_mode = False
        self._is_graph_mode = False
        self._is_algo_map_mode = True
        self._render_algo_map_3d()

    def _render_algo_map_3d(self) -> None:
        if self._algo_result is None:
            return
        vec = np.array(self._algo_result["map_3d"], dtype=np.float32, copy=True)
        vmax = float(np.percentile(vec, 98.0))
        if vmax <= 1e-6:
            vmax = float(np.max(vec)) if float(np.max(vec)) > 1e-6 else 1.0
        self._last_displayed_vec = vec
        self.lbl_time.setText(f"Карта: {self._algo_result['algorithm']}")
        self.brain_view.update_activity(vec, vmax=vmax)
        self.brain_view.update()
        self._refresh_top_rois_list(vec)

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
        self.states_tab.btn_run_algorithm.setEnabled(True)
        self.states_tab.btn_compare_states.setEnabled(True)
        self.states_tab.btn_detect_states.setEnabled(True)
        self.graphs_tab.btn_build_graph.setEnabled(True)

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

        dyn_synced = self._has_dynamic_graph_sync()
        if dyn_synced:
            self._sync_dynamic_graph_to_time(self._current_time)
        elif (
            source == "roi"
            and self._roi_data is not None
            and not self._is_tmap_mode
            and not self._is_algo_map_mode
            and not self._is_group_tmap_mode
            and not self._is_graph_mode
        ):
            vec = self._roi_data[:, idx]
            self._last_displayed_vec = vec
            self.brain_view.update_activity(vec, vmax=self._vmax_dynamic)
            self._refresh_top_rois_list(vec)

        self.slider_time.blockSignals(True)
        self.slider_time.setValue(idx)
        self.slider_time.blockSignals(False)

        if (
            not self._is_tmap_mode
            and not self._is_algo_map_mode
            and not self._is_group_tmap_mode
            and (not self._is_graph_mode or dyn_synced)
        ):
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
            prefix = "t=" if (self._is_tmap_mode or self._is_group_tmap_mode) else ""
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
            self._is_tmap_mode = False
        if self._is_algo_map_mode:
            self._is_algo_map_mode = False
        if self._is_group_tmap_mode:
            self._is_group_tmap_mode = False
        if self._is_graph_mode and not self._has_dynamic_graph_sync():
            self._is_graph_mode = False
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
                self._is_tmap_mode = False
            if self._is_algo_map_mode:
                self._is_algo_map_mode = False
            if self._is_group_tmap_mode:
                self._is_group_tmap_mode = False
            if self._is_graph_mode:
                self._is_graph_mode = False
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
        start_dir = "data" if Path("data").exists() else ""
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
        self._register_or_update_current_in_session(path=path, meta_payload=payload)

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
        if self._active_session_id is None:
            self._register_or_update_current_in_session(path=path, meta_payload=None)
        else:
            self._sync_active_to_session()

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
        self._sync_active_to_session()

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
        self._sync_active_to_session()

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
        self._session_items.clear()
        self._active_session_id = None
        self._group_result = None
        self._is_group_tmap_mode = False
        self.session_panel.refresh_items([], None)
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

    def _on_cortex_opacity_changed(self, value: int) -> None:
        self.view_tab.lbl_cortex_opacity.setText(tr("lbl_cortex_opacity", self._lang, val=value))
        self.brain_view.set_cortex_opacity(value / 100.0)

    # ------------------------------------------------------------------
    # Сессия из нескольких файлов, пакетная обработка и групповое ЗГ vs ОГ
    # ------------------------------------------------------------------

    def _find_session_item(self, item_id: str | None) -> dict[str, Any] | None:
        if not item_id:
            return None
        return next((it for it in self._session_items if it["id"] == item_id), None)

    def _make_session_item_from_eeg_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        path: Path = payload["path"]
        eeg_data = payload["eeg_data"]
        return {
            "id": uuid.uuid4().hex[:10],
            "name": path.name,
            "path": path,
            "raw_eeg": eeg_data,
            "clean_eeg": None,
            "eeg_signals": payload["signals"],
            "eeg_ch_names": payload["ch_names"],
            "eeg_times": payload["times"],
            "eeg_sfreq": float(payload["sfreq"]),
            "duration_sec": float(payload["duration_sec"]),
            "data_type": str(payload["data_type"]),
            "events_map": extract_events_summary(eeg_data),
            "ec_intervals": [],
            "eo_intervals": [],
            "states_shown": False,
            "roi_raw_data": None,
            "roi_names": list(self.brain_view.roi_names),
            "roi_times": None,
            "roi_sfreq": DEFAULT_SFREQ,
            "roi_file_path": None,
        }

    def _make_session_item_from_roi_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        path: Path = payload["path"]
        roi_arr: np.ndarray = np.asarray(payload["roi_data"], dtype=np.float32)
        times = np.arange(roi_arr.shape[1], dtype=np.float64) / DEFAULT_SFREQ
        return {
            "id": uuid.uuid4().hex[:10],
            "name": path.name,
            "path": path,
            "raw_eeg": None,
            "clean_eeg": None,
            "eeg_signals": None,
            "eeg_ch_names": [],
            "eeg_times": None,
            "eeg_sfreq": DEFAULT_SFREQ,
            "duration_sec": float(times[-1]) if len(times) > 1 else 0.0,
            "data_type": "ROI .npy",
            "events_map": {},
            "ec_intervals": [],
            "eo_intervals": [],
            "states_shown": False,
            "roi_raw_data": roi_arr,
            "roi_names": list(self.brain_view.roi_names),
            "roi_times": times,
            "roi_sfreq": DEFAULT_SFREQ,
            "roi_file_path": path,
        }

    def _sync_active_to_session(self) -> None:
        item = self._find_session_item(self._active_session_id)
        if item is None:
            return
        item["raw_eeg"] = self._raw_eeg
        item["clean_eeg"] = self._clean_eeg
        item["eeg_signals"] = self._eeg_signals
        item["eeg_ch_names"] = list(self._eeg_ch_names)
        item["eeg_times"] = self._eeg_times
        item["events_map"] = dict(self._events_map)
        item["ec_intervals"] = list(self._ec_intervals)
        item["eo_intervals"] = list(self._eo_intervals)
        item["states_shown"] = bool(self._states_shown)
        item["roi_raw_data"] = self._roi_raw_data
        item["roi_names"] = list(self._roi_names)
        item["roi_times"] = self._roi_times
        item["roi_sfreq"] = float(self._roi_sfreq)
        item["roi_file_path"] = self._roi_file_path
        self.session_panel.refresh_items(self._session_items, self._active_session_id)
        self._sync_diag_session_list()

    def _sync_diag_session_list(self) -> None:
        self.diag_tab.update_session_files(self._session_items, self.session_panel.checked_ids())

    def _register_or_update_current_in_session(
        self,
        path: Path,
        meta_payload: dict[str, Any] | None,
    ) -> None:
        resolved = path.resolve()
        existing = next(
            (it for it in self._session_items if it.get("path") is not None and Path(it["path"]).resolve() == resolved),
            None,
        )
        if existing is not None:
            self._active_session_id = existing["id"]
            if meta_payload is not None:
                existing["eeg_sfreq"] = float(meta_payload["sfreq"])
                existing["duration_sec"] = float(meta_payload["duration_sec"])
                existing["data_type"] = str(meta_payload["data_type"])
            self._sync_active_to_session()
            return

        new_item: dict[str, Any] = {
            "id": uuid.uuid4().hex[:10],
            "name": path.name,
            "path": path,
            "eeg_sfreq": float(meta_payload["sfreq"]) if meta_payload else float(self._roi_sfreq),
            "duration_sec": float(meta_payload["duration_sec"]) if meta_payload else (
                float(self._roi_times[-1] - self._roi_times[0])
                if self._roi_times is not None and len(self._roi_times) > 1
                else 0.0
            ),
            "data_type": str(meta_payload["data_type"]) if meta_payload else "ROI .npy",
        }
        self._session_items.append(new_item)
        self._active_session_id = new_item["id"]
        self._sync_active_to_session()
        self.session_panel.refresh_items(
            self._session_items, self._active_session_id, auto_check_new_ids={new_item["id"]}
        )

    def _activate_session_item(self, item_id: str) -> None:
        target = self._find_session_item(item_id)
        if target is None:
            return
        if self._active_session_id and self._active_session_id != item_id:
            self._sync_active_to_session()

        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))

        self._active_session_id = item_id
        self._raw_eeg = target.get("raw_eeg")
        self._clean_eeg = target.get("clean_eeg")
        self._eeg_file_path = target.get("path") if self._raw_eeg is not None else None
        self._eeg_signals = target.get("eeg_signals")
        self._eeg_ch_names = list(target.get("eeg_ch_names") or [])
        self._eeg_times = target.get("eeg_times")
        self._events_map = dict(target.get("events_map") or {})
        self._ec_intervals = list(target.get("ec_intervals") or [])
        self._eo_intervals = list(target.get("eo_intervals") or [])
        self._states_shown = bool(target.get("states_shown") or (self._ec_intervals and self._eo_intervals))

        self._current_frame = 0
        self._current_time = (
            float(self._eeg_times[0]) if self._eeg_times is not None and len(self._eeg_times) > 0 else 0.0
        )
        self._clear_roi_state()
        self.eeg_plot.clear_data()

        if self._raw_eeg is not None:
            src_eeg = self._clean_eeg if self._clean_eeg is not None else self._raw_eeg
            self.lbl_eeg_status.setText(
                f"EEG: {target['name']} ({target.get('data_type', 'Raw')}, "
                f"{target.get('eeg_sfreq', 0):.0f} Hz, {target.get('duration_sec', 0):.1f} s)"
            )
            self.btn_run_sloreta.setEnabled(True)
            self.states_tab.btn_compare_states.setEnabled(True)
            self.states_tab.btn_detect_states.setEnabled(True)
            self.brain_view.update_electrodes(
                ch_names=list(src_eeg.ch_names),
                montage=src_eeg.get_montage(),
            )
            if self._eeg_signals is not None and self._eeg_times is not None:
                self.eeg_plot.set_eeg_data(self._eeg_signals, self._eeg_ch_names, self._eeg_times)
                self.eeg_plot.set_current_time(self._current_time)
            self._populate_event_combos()
            n_samples = len(self._eeg_times) if self._eeg_times is not None else 0
            self.slider_time.blockSignals(True)
            self.slider_time.setRange(0, max(0, n_samples - 1))
            self.slider_time.setValue(0)
            self.slider_time.blockSignals(False)
            self.lbl_time.setText(
                tr("time_label", self._lang, t=self._current_time, cur=1 if n_samples else 0, tot=n_samples)
            )
        else:
            self.lbl_eeg_status.setText(tr("eeg_not_loaded", self._lang))
            self.btn_run_sloreta.setEnabled(False)
            self.states_tab.combo_ec_event.clear()
            self.states_tab.combo_eo_event.clear()
            self.brain_view.update_electrodes(DEFAULT_ELECTRODES)

        if target.get("roi_raw_data") is not None:
            self._roi_file_path = target.get("roi_file_path")
            r_raw = target["roi_raw_data"]
            r_names = list(target.get("roi_names") or self.brain_view.roi_names)
            r_sfreq = float(target.get("roi_sfreq") or DEFAULT_SFREQ)
            r_times = target.get("roi_times")
            if r_times is None or len(r_times) != r_raw.shape[1]:
                r_times = self._current_time + np.arange(r_raw.shape[1], dtype=np.float64) / r_sfreq
            self._apply_roi_dataset(r_raw, r_names, r_times, r_sfreq, target["name"])

        if self._states_shown and (self._ec_intervals or self._eo_intervals):
            self.eeg_plot.set_state_intervals(self._ec_intervals, self._eo_intervals)
            self.states_tab.populate_intervals_table(self._ec_intervals, self._eo_intervals)
            self.states_tab.btn_clear_states.setEnabled(True)
            self.lbl_cursor_state.setVisible(True)
            self._update_cursor_state_badge()
        else:
            self.states_tab.populate_intervals_table([], [])
            self.states_tab.btn_clear_states.setEnabled(False)
            self.lbl_cursor_state.setVisible(False)

        self._refresh_top_electrodes_list(self._current_time, full_record=self._is_average_mode)
        self.session_panel.refresh_items(self._session_items, self._active_session_id)
        self.log(f"Активная запись сессии: {target['name']}")

    def _on_session_item_activated(self, item_id: str) -> None:
        if item_id != self._active_session_id:
            self._activate_session_item(item_id)

    def _on_session_item_removed(self, item_id: str) -> None:
        self._session_items = [it for it in self._session_items if it["id"] != item_id]
        if self._active_session_id == item_id:
            self._active_session_id = None
            if self._session_items:
                self._activate_session_item(self._session_items[0]["id"])
            else:
                self.session_panel.refresh_items([], None)
                self._reset_scene_to_empty(tr("status_ready", self._lang))
        else:
            self.session_panel.refresh_items(self._session_items, self._active_session_id)
        self._sync_diag_session_list()

    def _on_load_multi_eeg_clicked(self) -> None:
        start_dir = "data" if Path("data").exists() else ""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr("tb_open_multi_eeg", self._lang),
            start_dir,
            "EEG files (*.set *.edf *.bdf *.fif *.vhdr);;All files (*.*)",
        )
        if not paths:
            return
        self._sync_active_to_session()
        worker = LoadMultipleEEGWorker(paths, max_preview_channels=10, parent=self)
        self._start_worker(worker, self._on_multi_eeg_loaded, f"Загрузка {len(paths)} файлов ЭЭГ...")

    def _on_multi_eeg_loaded(self, payload: dict[str, Any]) -> None:
        new_ids: set[str] = set()
        first_id: str | None = None
        for p_item in payload.get("items", []):
            resolved = Path(p_item["path"]).resolve()
            existing = next(
                (it for it in self._session_items if it.get("path") is not None and Path(it["path"]).resolve() == resolved),
                None,
            )
            if existing is not None:
                first_id = first_id or existing["id"]
                continue
            item = self._make_session_item_from_eeg_payload(p_item)
            self._session_items.append(item)
            new_ids.add(item["id"])
            first_id = first_id or item["id"]

        self.session_panel.refresh_items(
            self._session_items, self._active_session_id, auto_check_new_ids=new_ids
        )
        if first_id is not None:
            self._activate_session_item(first_id)

        errs = payload.get("errors") or []
        self.log(f"В сессию добавлено ЭЭГ-файлов: {len(new_ids)} (всего {len(self._session_items)}).")
        if errs:
            QMessageBox.warning(self, "Мультизагрузка ЭЭГ", "Часть файлов не загрузилась:\n" + "\n".join(errs))

    def _on_load_multi_roi_clicked(self) -> None:
        start_dir = "data/processed" if Path("data/processed").exists() else ""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr("tb_open_multi_npy", self._lang),
            start_dir,
            "NumPy arrays (*.npy)",
        )
        if not paths:
            return
        self._sync_active_to_session()
        worker = LoadMultipleROIWorker(paths, parent=self)
        self._start_worker(worker, self._on_multi_roi_loaded, f"Загрузка {len(paths)} матриц .npy...")

    def _on_multi_roi_loaded(self, payload: dict[str, Any]) -> None:
        new_ids: set[str] = set()
        first_id: str | None = None
        for p_item in payload.get("items", []):
            resolved = Path(p_item["path"]).resolve()
            existing = next(
                (it for it in self._session_items if it.get("path") is not None and Path(it["path"]).resolve() == resolved),
                None,
            )
            if existing is not None:
                first_id = first_id or existing["id"]
                continue
            item = self._make_session_item_from_roi_payload(p_item)
            self._session_items.append(item)
            new_ids.add(item["id"])
            first_id = first_id or item["id"]

        self.session_panel.refresh_items(
            self._session_items, self._active_session_id, auto_check_new_ids=new_ids
        )
        if first_id is not None:
            self._activate_session_item(first_id)

        errs = payload.get("errors") or []
        self.log(f"В сессию добавлено .npy матриц: {len(new_ids)} (всего {len(self._session_items)}).")
        if errs:
            QMessageBox.warning(self, "Мультизагрузка .npy", "Часть файлов не загрузилась:\n" + "\n".join(errs))

    def _on_batch_process_clicked(self) -> None:
        self._sync_active_to_session()
        checked = set(self.session_panel.checked_ids())
        targets = [it for it in self._session_items if it["id"] in checked and it.get("raw_eeg") is not None]
        if not targets:
            QMessageBox.warning(
                self,
                "Пакетная обработка",
                "Отметьте галочками хотя бы один ЭЭГ-файл в панели сессии.",
            )
            return

        need_work = [it for it in targets if it.get("roi_raw_data") is None]
        force = False
        if not need_work:
            ans = QMessageBox.question(
                self,
                "Пакетная обработка",
                "Для всех отмеченных файлов sLORETA уже рассчитана. Пересчитать заново?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            force = True

        worker = BatchProcessSessionWorker(
            items=targets,
            l_freq=float(self.prep_tab.spin_lfreq.value()),
            h_freq=float(self.prep_tab.spin_hfreq.value()),
            notch_freq=50.0 if self.prep_tab.chk_notch.isChecked() else None,
            use_car=bool(self.prep_tab.chk_car.isChecked()),
            use_ica=bool(self.prep_tab.chk_ica.isChecked()),
            run_preprocess=True,
            run_sloreta=True,
            force_recompute=force,
            snr=3.0,
            target_sfreq=DEFAULT_SFREQ,
            chunk_sec=2.0,
            subjects_dir=self._subjects_dir,
            roi_names=self.brain_view.roi_names,
            parent=self,
        )
        self._start_worker(
            worker,
            self._on_batch_process_finished,
            f"Пакетная очистка + sLORETA ({len(targets)} файлов)...",
        )

    def _on_batch_process_finished(self, payload: dict[str, Any]) -> None:
        updates: dict[str, dict[str, Any]] = payload.get("updates", {})
        for it in self._session_items:
            upd = updates.get(it["id"])
            if upd:
                it.update(upd)
                if it.get("ec_intervals") and it.get("eo_intervals"):
                    it["states_shown"] = True

        self.session_panel.refresh_items(self._session_items, self._active_session_id)
        if self._active_session_id and self._active_session_id in updates:
            self._activate_session_item(self._active_session_id)

        errs = payload.get("errors") or []
        msg = f"Пакетная обработка завершена: готово {len(updates)} файлов."
        self.log(msg)
        if errs:
            QMessageBox.warning(self, "Пакетная обработка", msg + "\n\nОшибки:\n" + "\n".join(errs))
        else:
            QMessageBox.information(self, "Пакетная обработка", msg)

    def _on_group_compare_clicked(self) -> None:
        self._sync_active_to_session()
        checked = set(self.session_panel.checked_ids())
        selected = [it for it in self._session_items if it["id"] in checked]
        ready = [it for it in selected if it.get("roi_raw_data") is not None]

        if len(ready) < 2:
            QMessageBox.warning(
                self,
                "Групповое сравнение ЗГ и ОГ",
                "Отметьте минимум 2 записи с рассчитанной sLORETA (или нажмите «Пакет: sLORETA»).",
            )
            return

        fmin, fmax = self.states_tab.combo_compare_band.currentData()
        band_label = self.states_tab.combo_compare_band.currentText()

        records: list[dict[str, Any]] = []
        for it in ready:
            r_times = it.get("roi_times")
            t_off = float(r_times[0]) if r_times is not None and len(r_times) > 0 else 0.0
            records.append(
                {
                    "name": it["name"],
                    "roi_data": it["roi_raw_data"],
                    "sfreq": float(it.get("roi_sfreq") or DEFAULT_SFREQ),
                    "t_offset": t_off,
                    "eeg_data": it.get("clean_eeg") if it.get("clean_eeg") is not None else it.get("raw_eeg"),
                    "ec_intervals": list(it.get("ec_intervals") or []),
                    "eo_intervals": list(it.get("eo_intervals") or []),
                }
            )

        worker = GroupComparisonWorker(
            records=records,
            roi_names=self._roi_names,
            fmin=float(fmin),
            fmax=float(fmax),
            band_label=band_label,
            lang=self._lang,
            parent=self,
        )
        self._start_worker(
            worker,
            self._on_group_compare_finished,
            f"Групповое сравнение ЗГ/ОГ ({len(records)} записей)...",
        )

    def _on_group_compare_finished(self, result: dict[str, Any]) -> None:
        self._group_result = result
        self.log(
            f"Групповое ЗГ vs ОГ (N={result['n_recordings']}): "
            f"FDR<0.05 = {result['n_significant_fdr']}/68, "
            f"ср. подавление = {result['mean_suppression_global']:+.1f}%."
        )
        dlg = GroupComparisonDialog(result, lang=self._lang, parent=self)
        dlg.roi_selected.connect(self._on_roi_selected_from_list)
        dlg.show_tmap_requested.connect(self._activate_group_tmap_from_dialog)
        dlg.exec()

    def _activate_group_tmap_from_dialog(self) -> None:
        if self._group_result is None:
            return
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False
        self._is_tmap_mode = False
        self._is_algo_map_mode = False
        self._is_graph_mode = False
        self._is_group_tmap_mode = True

        t_vec = np.array(self._group_result["t_map_3d"], dtype=np.float32, copy=True)
        vmax = float(np.percentile(t_vec, 98.0))
        if vmax <= 1e-6:
            vmax = float(np.max(t_vec)) if float(np.max(t_vec)) > 1e-6 else 1.0
        self._last_displayed_vec = t_vec
        self.lbl_time.setText(tr("time_group_tmap", self._lang))
        self.brain_view.update_activity(t_vec, vmax=vmax)
        self.brain_view.update()
        self._refresh_top_rois_list(t_vec)

    # ------------------------------------------------------------------
    # Вкладка 4: Графы связности (3D-рёбра, динамика A(t), сборка .npz)
    # ------------------------------------------------------------------

    def _resolve_segment_intervals(self, seg_code: str) -> list[tuple[float, float]] | None:
        if seg_code == "all":
            return None
        if not self._ec_intervals and not self._eo_intervals:
            self._on_detect_states_clicked()
        if seg_code == "ec":
            return list(self._ec_intervals)
        if seg_code == "eo":
            return list(self._eo_intervals)
        return None

    def _on_build_graph_clicked(self) -> None:
        if self._roi_raw_data is None:
            QMessageBox.warning(self, "Графы связности", "Сначала рассчитайте sLORETA (68 зон).")
            return

        seg_code = str(self.graphs_tab.combo_segment.currentData() or "all")
        intervals = self._resolve_segment_intervals(seg_code)
        if seg_code in ("ec", "eo") and not intervals:
            QMessageBox.warning(
                self,
                "Графы связности",
                f"Не найдены интервалы для сегмента '{seg_code.upper()}'. Выполните разметку во вкладке 3 или выберите «Вся запись».",
            )
            return

        measure = str(self.graphs_tab.combo_measure.currentData() or "dwpli")
        band_id = str(self.graphs_tab.combo_band.currentData() or "alpha")
        density = float(self.graphs_tab.spin_density.value()) / 100.0
        top_k = max(40, int(self.graphs_tab.spin_top_edges.value()))
        include_dyn = bool(self.graphs_tab.chk_dynamic.isChecked())

        worker = GraphAnalysisWorker(
            roi_data=self._roi_raw_data,
            sfreq=self._roi_sfreq,
            roi_names=self._roi_names,
            intervals=intervals,
            measure=measure,
            band_id=band_id,
            density=density,
            top_edges_k=top_k,
            include_dynamic=include_dyn,
            lang=self._lang,
            parent=self,
        )
        self._start_worker(worker, self._on_graph_finished, f"Граф {measure.upper()} ({band_id})...")

    def _has_dynamic_graph_sync(self) -> bool:
        return (
            self._is_graph_mode
            and self._graph_result is not None
            and self._graph_result.get("dynamic_matrices") is not None
            and self.graphs_tab.chk_sync_dyn_playback.isChecked()
        )

    def _render_graph_3d(
        self,
        mat: np.ndarray,
        node_strength: np.ndarray,
        update_time_label: bool = True,
    ) -> None:
        ns = np.maximum(np.asarray(node_strength, dtype=np.float32), 0.0)
        vmax = float(np.percentile(ns, 98.0))
        if vmax <= 1e-6:
            vmax = float(np.max(ns)) if float(np.max(ns)) > 1e-6 else 0.1

        top_k = int(self.graphs_tab.spin_top_edges.value())
        self.brain_view.update_activity(ns, vmax=vmax)
        self.brain_view.update_connectivity_graph(mat, node_strength=None, top_k=top_k)
        self._last_displayed_vec = ns
        self._refresh_top_rois_list(ns)
        if update_time_label:
            self.lbl_time.setText(tr("time_graph", self._lang))

    def _sync_dynamic_graph_to_time(self, t_sec: float, force: bool = False) -> None:
        if self._graph_result is None:
            return
        dyn_mats = self._graph_result.get("dynamic_matrices")
        dyn_str = self._graph_result.get("dynamic_strengths")
        dyn_times = self._graph_result.get("dynamic_times")
        if dyn_mats is None or dyn_str is None or dyn_times is None or len(dyn_times) == 0:
            return

        t0 = float(self._roi_times[0]) if self._roi_times is not None and len(self._roi_times) > 0 else 0.0
        t_rel = float(t_sec) - t0
        w_idx = int(np.argmin(np.abs(dyn_times - t_rel)))
        if force or w_idx != self._last_dyn_graph_idx:
            self._last_dyn_graph_idx = w_idx
            self._render_graph_3d(dyn_mats[w_idx], dyn_str[w_idx], update_time_label=False)
            self.graphs_tab.set_dynamic_window_status(w_idx, len(dyn_times), float(dyn_times[w_idx]))

    def _on_graph_finished(self, result: dict[str, Any]) -> None:
        self._graph_result = result
        self._last_dyn_graph_idx = -1
        self.graphs_tab.set_graph_result(result)

        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False
        self._is_tmap_mode = False
        self._is_algo_map_mode = False
        self._is_group_tmap_mode = False
        self._is_graph_mode = True

        # Делаем кору полупрозрачной, чтобы хорошо видеть внутренние 3D-рёбра
        if self.view_tab.slider_cortex_opacity.value() > 65:
            self.view_tab.slider_cortex_opacity.setValue(55)
        self.view_tab.chk_conn_edges.setChecked(True)

        if self._has_dynamic_graph_sync():
            self._sync_dynamic_graph_to_time(self._current_time, force=True)
        else:
            self._render_graph_3d(result["matrix"], result["node_strength"], update_time_label=True)

        gm = result["global_metrics"]
        self.log(
            f"Граф {result['measure'].upper()} ({result['band_id']}): "
            f"mean={gm['mean_conn']:.4f}, eff={gm['global_efficiency']:.4f}, clust={gm['mean_clustering']:.4f}."
        )

    def _on_dynamic_sync_toggled(self, checked: bool) -> None:
        if self._graph_result is None:
            return
        self._is_graph_mode = True
        self._last_dyn_graph_idx = -1
        if checked and self._graph_result.get("dynamic_matrices") is not None:
            self._sync_dynamic_graph_to_time(self._current_time, force=True)
        else:
            self.graphs_tab.set_static_graph_status()
            self._render_graph_3d(
                self._graph_result["matrix"],
                self._graph_result["node_strength"],
                update_time_label=True,
            )

    def _on_graph_top_edges_changed(self, _top_k: int) -> None:
        if not self._is_graph_mode or self._graph_result is None:
            return
        if self._has_dynamic_graph_sync():
            self._sync_dynamic_graph_to_time(self._current_time, force=True)
        else:
            self._render_graph_3d(
                self._graph_result["matrix"],
                self._graph_result["node_strength"],
                update_time_label=True,
            )

    def _on_graph_edge_selected(self, roi_i: int, roi_j: int) -> None:
        self._on_roi_selected_from_list(roi_i)
        name_i = translate_roi_name(self._roi_names[roi_i], lang=self._lang, include_raw=False)
        name_j = translate_roi_name(self._roi_names[roi_j], lang=self._lang, include_raw=False)
        self.log(f"Ребро графа: {name_i} <-> {name_j}")

    def _on_clear_graph_clicked(self) -> None:
        self._is_graph_mode = False
        self._last_dyn_graph_idx = -1
        self.brain_view.clear_connectivity_graph()
        self.view_tab.slider_cortex_opacity.setValue(100)
        self.graphs_tab.btn_clear_graph.setEnabled(False)
        if self._roi_data is not None:
            self._render_frame(self._current_frame, sync_plot=True)

    def _on_rebuild_npz_clicked(self) -> None:
        manifest_path = Path(self.graphs_tab.edit_manifest.text().strip())
        if not manifest_path.exists():
            QMessageBox.warning(self, "Датасет", f"Манифест не найден:\n{manifest_path}")
            return
        npz_cur = Path(self.diag_tab.edit_npz_path.text().strip() or "results/phase3b/dynamic_dwpli.npz")
        out_dir = npz_cur.parent if npz_cur.suffix == ".npz" else Path("results/phase3b")
        worker = BuildDynamicDatasetWorker(manifest_path=manifest_path, out_dir=out_dir, workers=2, parent=self)
        self._start_worker(worker, self._on_rebuild_npz_finished, "Сборка dynamic_dwpli.npz (+Россо)...")

    def _on_rebuild_npz_finished(self, payload: dict[str, Any]) -> None:
        npz_path = Path(payload["npz_path"])
        self.graphs_tab.lbl_dataset_status.setText(f"Готово: {npz_path}")
        self.diag_tab.edit_npz_path.setText(str(npz_path))
        self.diag_tab.refresh_paths_metadata()
        self.log(f"Динамический датасет обновлён: {npz_path}")
        QMessageBox.information(
            self,
            "Датасет собран",
            f"Файл успешно обновлён (включая метрики Россо):\n{npz_path}",
        )

    # ------------------------------------------------------------------
    # Вкладка 5: Обучение MiniBrainNetCNN и ИИ-диагностика
    # ------------------------------------------------------------------

    def _on_train_model_clicked(self) -> None:
        npz_path = Path(self.diag_tab.edit_npz_path.text().strip())
        if not npz_path.exists():
            QMessageBox.warning(self, "Обучение ИИ", f"База .npz не найдена:\n{npz_path}")
            return

        state = self.diag_tab.combo_train_state.currentText()
        bands = self.diag_tab.combo_train_bands.currentText()
        epochs = int(self.diag_tab.spin_epochs.value())
        holdout = str(self.diag_tab.combo_holdout.currentData() or "")
        use_psd = bool(self.diag_tab.chk_feat_psd.isChecked())
        nl_feats = self.diag_tab.selected_nl_features()

        suffix = "_rosso" if nl_feats else ""
        default_out = Path("artifacts") / f"brainnet_{state.lower()}_{bands}{suffix}.pt"
        out_str, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить обученную модель (.pt)",
            str(default_out),
            "PyTorch (*.pt)",
        )
        if not out_str:
            return

        worker = TrainModelWorker(
            data_path=npz_path,
            out_path=out_str,
            state=state,
            bands=bands,
            use_psd_feat=use_psd,
            nl_features=nl_feats,
            epochs=epochs,
            holdout_subject=holdout,
            parent=self,
        )
        self._start_worker(worker, self._on_train_model_finished, f"Обучение MiniBrainNetCNN ({state}, {bands})...")

    def _on_train_model_finished(self, info: dict[str, Any]) -> None:
        self.diag_tab.edit_model_path.setText(str(info["out_path"]))
        self.diag_tab.refresh_paths_metadata()
        nl_s = ", ".join(info["nl_features"]) if info["nl_features"] else "нет"
        summary = (
            f"Сохранено: {Path(info['out_path']).name} ({info['size_kb']:.1f} КБ) | "
            f"субъектов={info['n_subjects']}, in-sample acc={info['in_sample_train_acc']:.3f}, "
            f"Россо: {nl_s} ({info['elapsed_sec']:.1f} с)"
        )
        self.diag_tab.lbl_train_status.setText(summary)
        self.log(summary)
        QMessageBox.information(self, "Обучение завершено", summary)

    def _on_run_diagnostics_clicked(self) -> None:
        mode = self.diag_tab.active_mode()
        model_path = Path(self.diag_tab.edit_model_path.text().strip())
        npz_path = Path(self.diag_tab.edit_npz_path.text().strip())

        if mode in ("session_all", "session_one_vs_all"):
            self._sync_active_to_session()
            checked = set(self.session_panel.checked_ids())
            targets = [it for it in self._session_items if it["id"] in checked]
            if len(targets) < 2:
                QMessageBox.warning(
                    self,
                    "Мультисравнение сессии",
                    "Отметьте галочками минимум 2 файла в панели «Сессия записей» сверху.",
                )
                return

            run_ai = bool(self.diag_tab.chk_pipe_ai.isChecked())
            if run_ai and not model_path.exists():
                QMessageBox.warning(
                    self,
                    "Диагностика ИИ",
                    f"Файл ИИ-модели не найден:\n{model_path}\n\nСнимите галочку ИИ или выберите .pt модель.",
                )
                return

            focus_id = str(self.diag_tab.combo_focus_file.currentData() or targets[0]["id"])
            seg_code = str(self.diag_tab.combo_cur_seg.currentData() or "eo")
            prep_params = {
                "l_freq": float(self.prep_tab.spin_lfreq.value()),
                "h_freq": float(self.prep_tab.spin_hfreq.value()),
                "notch_freq": 50.0 if self.prep_tab.chk_notch.isChecked() else None,
                "use_car": bool(self.prep_tab.chk_car.isChecked()),
                "use_ica": bool(self.prep_tab.chk_ica.isChecked()),
            }
            worker = SessionMultiDiagnosticsWorker(
                items=targets,
                mode=mode,
                focus_id=focus_id,
                segment=seg_code,
                auto_sloreta=bool(self.diag_tab.chk_pipe_auto_sloreta.isChecked()),
                run_algorithm=bool(self.diag_tab.chk_pipe_algo.isChecked()),
                algorithm_id=str(self.diag_tab.combo_pipe_algo.currentData() or "power"),
                run_graph=bool(self.diag_tab.chk_pipe_graph.isChecked()),
                graph_band_id=str(self.diag_tab.combo_pipe_band.currentData() or "alpha"),
                run_ai=run_ai,
                model_path=model_path if run_ai else None,
                prep_params=prep_params,
                roi_names=self.brain_view.roi_names,
                subjects_dir=self._subjects_dir,
                lang=self._lang,
                parent=self,
            )
            self._start_worker(
                worker,
                self._on_diagnostics_finished,
                f"Комплексный анализ {len(targets)} файлов сессии...",
            )
            return

        if not model_path.exists():
            QMessageBox.warning(self, "Диагностика ИИ", f"Файл модели не найден:\n{model_path}")
            return

        if mode == "current_recording":
            if self._roi_raw_data is None:
                QMessageBox.warning(
                    self,
                    "Диагностика ИИ",
                    "Сначала откройте ЭЭГ и рассчитайте sLORETA (68 зон) либо загрузите .npy.",
                )
                return
            seg_code = str(self.diag_tab.combo_cur_seg.currentData() or "eo")
            intervals = self._resolve_segment_intervals(seg_code)
            if seg_code in ("ec", "eo") and not intervals:
                QMessageBox.warning(
                    self,
                    "Диагностика ИИ",
                    f"Не найдены интервалы {seg_code.upper()}. Выполните разметку или выберите «Вся запись».",
                )
                return
            rec_label = (
                self._eeg_file_path.stem
                if self._eeg_file_path is not None
                else (self._roi_file_path.stem if self._roi_file_path is not None else "current")
            )
            worker = DiagnosticsWorker(
                model_path=model_path,
                mode=mode,
                roi_data=self._roi_raw_data,
                sfreq=self._roi_sfreq,
                intervals=intervals,
                recording_label=f"{rec_label}:{seg_code.upper()}",
                parent=self,
            )
            self._start_worker(worker, self._on_diagnostics_finished, "ИИ-анализ текущей записи...")
            return

        if not npz_path.exists():
            QMessageBox.warning(self, "Диагностика ИИ", f"База .npz не найдена:\n{npz_path}")
            return

        subj_a = self.diag_tab.combo_subj_a.currentText().strip()
        subj_b = self.diag_tab.combo_subj_b.currentText().strip()
        cond_a = self.diag_tab.combo_cond_a.currentText().strip()
        cond_b = self.diag_tab.combo_cond_b.currentText().strip()
        by_tr = bool(self.diag_tab.chk_by_transition.isChecked())

        if mode == "pair_subjects" and subj_a == subj_b:
            QMessageBox.warning(self, "Диагностика ИИ", "Выберите двух разных испытуемых для сравнения.")
            return
        if (mode == "transition" or (mode in ("pair_subjects", "one_vs_all", "cohort") and by_tr)) and cond_a == cond_b:
            QMessageBox.warning(self, "Диагностика ИИ", "Для перехода выберите два разных условия (A ≠ B).")
            return

        worker = DiagnosticsWorker(
            model_path=model_path,
            mode=mode,
            npz_path=npz_path,
            subject_a=subj_a,
            subject_b=subj_b,
            cond_a=cond_a,
            cond_b=cond_b,
            compare_by_transition=by_tr,
            parent=self,
        )
        self._start_worker(worker, self._on_diagnostics_finished, f"ИИ-диагностика ({mode})...")

    def _on_diagnostics_finished(self, payload: dict[str, Any]) -> None:
        self._diag_payload = payload
        self.diag_tab.btn_open_last_report.setEnabled(True)

        # Если мультипрогон сессии посчитал очистку/sLORETA/разметку — сразу кэшируем в сессию
        updates: dict[str, dict[str, Any]] = payload.get("session_updates") or {}
        if updates:
            for it in self._session_items:
                upd = updates.get(it["id"])
                if upd:
                    it.update(upd)
                    if it.get("ec_intervals") and it.get("eo_intervals"):
                        it["states_shown"] = True
            self.session_panel.refresh_items(self._session_items, self._active_session_id)
            if self._active_session_id and self._active_session_id in updates:
                self._activate_session_item(self._active_session_id)

        res = payload.get("result", {})
        mode = payload.get("mode", "")

        if res.get("mode") == "single":
            st = res.get("predicted_state", "?")
            p_map = res.get("probs", {})
            p_val = float(p_map.get(st, 0.0)) * 100.0
            p_act = float(res.get("active_vs_fon", {}).get("p_active", 0.0)) * 100.0
            brief = (
                f"<b>{res.get('label', '')}:</b> прогноз <b>{st}</b> ({p_val:.1f}%), "
                f"индекс активности {p_act:.1f}%"
            )
        elif res.get("mode") == "compare":
            d_act = float(res.get("delta_active_prob", 0.0)) * 100.0
            brief = (
                f"<b>{res.get('name_a')} → {res.get('name_b')}:</b> "
                f"сдвиг активности {d_act:+.1f} п.п."
            )
        elif res.get("mode") == "session_multi":
            brief = (
                f"<b>Сессия ({res.get('n_files', 0)} файлов):</b> "
                f"медиана сходства графов r = {float(res.get('median_r_graph', 0.0)):+.3f}"
            )
        else:
            brief = f"<b>Отчёт готов</b> (режим: {mode}). Нажмите «Открыть последний отчёт» для просмотра."

        self.diag_tab.lbl_diag_summary.setText(brief)
        self.log(f"ИИ-диагностика завершена ({mode}).")
        self._open_diagnostics_dialog()

    def _open_diagnostics_dialog(self) -> None:
        if self._diag_payload is None:
            return
        dlg = DiagnosticsReportDialog(self._diag_payload, lang=self._lang, parent=self)
        dlg.show_map_requested.connect(self._activate_diag_map_3d)
        dlg.exec()

    def _activate_diag_map_3d(self) -> None:
        if self._diag_payload is None or self._diag_payload.get("map_3d") is None:
            return
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setText(tr("btn_play", self._lang))
        if self._is_average_mode:
            self.btn_average.blockSignals(True)
            self.btn_average.setChecked(False)
            self.btn_average.blockSignals(False)
            self._is_average_mode = False
        self._is_tmap_mode = False
        self._is_group_tmap_mode = False
        self._is_graph_mode = False
        self._is_algo_map_mode = True

        vec = np.array(self._diag_payload["map_3d"], dtype=np.float32, copy=True)
        vmax = float(np.percentile(vec, 98.0))
        if vmax <= 1e-6:
            vmax = float(np.max(vec)) if float(np.max(vec)) > 1e-6 else 1.0
        self._last_displayed_vec = vec
        self.lbl_time.setText(str(self._diag_payload.get("map_3d_label", "Карта ИИ")))
        self.brain_view.update_activity(vec, vmax=vmax)
        self.brain_view.update()
        self._refresh_top_rois_list(vec)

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