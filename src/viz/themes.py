from __future__ import annotations

import pyqtgraph as pg

LIGHT_THEME: dict[str, str] = {
    "name": "light",
    "window_bg": "#f8fafc",
    "panel_bg": "#ffffff",
    "border": "#cbd5e1",
    "text": "#0f172a",
    "text_muted": "#475569",
    "accent": "#0284c7",
    "accent_hover": "#0369a1",
    "scene_bg": "#eef2f6",
    "scalar_text": "#0f172a",
    "label_text": "#0f172a",
    "label_box": "#ffffff",
    "plot_bg": "#ffffff",
    "plot_axis": "#334155",
    "plot_grid": "#cbd5e1",
    "cursor": "#0284c7",
}

DARK_THEME: dict[str, str] = {
    "name": "dark",
    "window_bg": "#0b0f17",
    "panel_bg": "#111827",
    "border": "#1e293b",
    "text": "#e2e8f0",
    "text_muted": "#94a3b8",
    "accent": "#0284c7",
    "accent_hover": "#0369a1",
    "scene_bg": "#0b0f17",
    "scalar_text": "#e2e8f0",
    "label_text": "#f8fafc",
    "label_box": "#0f172a",
    "plot_bg": "#0f141c",
    "plot_axis": "#94a3b8",
    "plot_grid": "#334155",
    "cursor": "#38bdf8",
}


def build_qt_stylesheet(theme: dict[str, str]) -> str:
    is_light = theme["name"] == "light"
    btn_bg = "#f1f5f9" if is_light else "#1e293b"
    btn_hover = "#e2e8f0" if is_light else "#334155"
    input_bg = "#ffffff" if is_light else "#0f172a"
    tab_bg = "#e2e8f0" if is_light else "#1e293b"

    return f"""
    QMainWindow, QWidget {{
        background-color: {theme["window_bg"]};
        color: {theme["text"]};
        font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
        font-size: 12px;
    }}
    QToolBar {{
        background-color: {theme["panel_bg"]};
        border-bottom: 1px solid {theme["border"]};
        spacing: 5px;
        padding: 4px 8px;
    }}
    QTabWidget::pane {{
        border: 1px solid {theme["border"]};
        background-color: {theme["panel_bg"]};
        border-radius: 6px;
    }}
    QTabBar::tab {{
        background-color: {tab_bg};
        color: {theme["text_muted"]};
        border: 1px solid {theme["border"]};
        padding: 6px 10px;
        margin-right: 2px;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        background-color: {theme["panel_bg"]};
        color: {theme["accent"]};
        border-bottom-color: {theme["panel_bg"]};
    }}
    QGroupBox {{
        background-color: {theme["panel_bg"]};
        border: 1px solid {theme["border"]};
        border-radius: 6px;
        margin-top: 10px;
        padding: 10px 8px 8px 8px;
        font-weight: 600;
        color: {theme["text"]};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
        color: {theme["accent"]};
    }}
    QPushButton, QToolButton {{
        background-color: {btn_bg};
        border: 1px solid {theme["border"]};
        border-radius: 5px;
        padding: 5px 9px;
        color: {theme["text"]};
        font-weight: 500;
    }}
    QPushButton:hover, QToolButton:hover {{
        background-color: {btn_hover};
        border-color: {theme["accent"]};
    }}
    QPushButton:checked, QToolButton:checked {{
        background-color: {theme["accent"]};
        border-color: {theme["accent"]};
        color: #ffffff;
    }}
    QPushButton:disabled, QToolButton:disabled {{
        color: {theme["text_muted"]};
        opacity: 0.55;
    }}
    QPushButton[accent="true"] {{
        background-color: {theme["accent"]};
        border-color: {theme["accent"]};
        color: #ffffff;
        font-weight: 600;
    }}
    QPushButton[accent="true"]:hover {{
        background-color: {theme["accent_hover"]};
    }}
    QComboBox, QDoubleSpinBox, QListWidget, QTextEdit, QTableWidget {{
        background-color: {input_bg};
        border: 1px solid {theme["border"]};
        border-radius: 5px;
        color: {theme["text"]};
        padding: 3px 6px;
    }}
    QHeaderView::section {{
        background-color: {btn_bg};
        color: {theme["text"]};
        border: 1px solid {theme["border"]};
        padding: 3px 5px;
        font-weight: 600;
    }}
    QStatusBar {{
        background-color: {theme["panel_bg"]};
        border-top: 1px solid {theme["border"]};
        color: {theme["text_muted"]};
    }}
    """


LIGHT_STYLE = build_qt_stylesheet(LIGHT_THEME)
DARK_STYLE = build_qt_stylesheet(DARK_THEME)


def configure_pyqtgraph(theme: dict[str, str] | None = None) -> None:
    t = theme or LIGHT_THEME
    pg.setConfigOption("background", t["plot_bg"])
    pg.setConfigOption("foreground", t["plot_axis"])
    pg.setConfigOptions(antialias=True)