from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.viz.i18n import tr


class SessionPanelWidget(QGroupBox):
    """Панель мультизагрузки и пакетного управления файлами текущей сессии."""

    add_eeg_requested = Signal()
    remove_selected_requested = Signal(str)
    recording_activated = Signal(str)
    batch_process_requested = Signal()
    group_compare_requested = Signal()
    selection_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lang = "ru"
        self._checked_ids: set[str] = set()
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        top_row = QHBoxLayout()
        top_row.setSpacing(4)

        self.btn_add_files = QPushButton()
        self.btn_add_files.clicked.connect(self.add_eeg_requested.emit)

        self.btn_check_all = QPushButton()
        self.btn_check_all.setFixedWidth(48)
        self.btn_check_all.clicked.connect(self._toggle_check_all)

        self.btn_remove = QPushButton("✕")
        self.btn_remove.setFixedWidth(28)
        self.btn_remove.setEnabled(False)
        self.btn_remove.clicked.connect(self._on_remove_clicked)

        top_row.addWidget(self.btn_add_files, stretch=1)
        top_row.addWidget(self.btn_check_all)
        top_row.addWidget(self.btn_remove)
        layout.addLayout(top_row)

        self.list_files = QListWidget()
        self.list_files.setMinimumHeight(56)
        self.list_files.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_files.itemClicked.connect(self._on_item_clicked)
        self.list_files.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.list_files, stretch=1)

        act_row = QHBoxLayout()
        act_row.setSpacing(4)

        self.btn_batch_process = QPushButton()
        self.btn_batch_process.setEnabled(False)
        self.btn_batch_process.clicked.connect(self.batch_process_requested.emit)

        self.btn_group_compare = QPushButton()
        self.btn_group_compare.setProperty("accent", "true")
        self.btn_group_compare.setEnabled(False)
        self.btn_group_compare.clicked.connect(self.group_compare_requested.emit)

        act_row.addWidget(self.btn_batch_process, stretch=1)
        act_row.addWidget(self.btn_group_compare, stretch=1)
        layout.addLayout(act_row)

        self.retranslate("ru")

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.setTitle(tr("grp_session", lang))
        self.btn_add_files.setText(tr("btn_session_add", lang))
        self.btn_check_all.setText(tr("btn_session_all", lang))
        self.btn_remove.setToolTip(tr("tip_session_remove", lang))
        self.btn_batch_process.setText(tr("btn_session_batch", lang))
        self.btn_batch_process.setToolTip(tr("tip_session_batch", lang))
        self.btn_group_compare.setText(tr("btn_session_group", lang))
        self.btn_group_compare.setToolTip(tr("tip_session_group", lang))

    def refresh_items(
        self,
        items: list[dict[str, Any]],
        active_id: str | None,
        auto_check_new_ids: set[str] | None = None,
    ) -> None:
        if auto_check_new_ids:
            self._checked_ids.update(auto_check_new_ids)
        valid_ids = {str(it["id"]) for it in items}
        self._checked_ids &= valid_ids

        self.list_files.blockSignals(True)
        self.list_files.clear()

        bold_font = QFont()
        bold_font.setBold(True)

        for it in items:
            item_id = str(it["id"])
            tags: list[str] = []
            if it.get("raw_eeg") is not None:
                tags.append("Clean" if it.get("clean_eeg") is not None else "EEG")
            if it.get("roi_raw_data") is not None:
                tags.append("sLORETA")
            if it.get("ec_intervals") and it.get("eo_intervals"):
                tags.append("EC/EO" if self._lang == "en" else "ЗГ/ОГ")

            prefix = "▸ " if item_id == active_id else ""
            badge = f"  [{', '.join(tags)}]" if tags else ""
            w_item = QListWidgetItem(f"{prefix}{it['name']}{badge}")
            w_item.setFlags(
                w_item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            w_item.setData(Qt.ItemDataRole.UserRole, item_id)
            w_item.setCheckState(
                Qt.CheckState.Checked if item_id in self._checked_ids else Qt.CheckState.Unchecked
            )
            if item_id == active_id:
                w_item.setFont(bold_font)
                w_item.setSelected(True)
            self.list_files.addItem(w_item)

        self.list_files.blockSignals(False)
        self._update_buttons_state(items)

    def checked_ids(self) -> list[str]:
        out: list[str] = []
        for row in range(self.list_files.count()):
            it = self.list_files.item(row)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                out.append(str(it.data(Qt.ItemDataRole.UserRole)))
        return out

    def set_busy(self, busy: bool, items: list[dict[str, Any]]) -> None:
        self.btn_add_files.setEnabled(not busy)
        self.btn_check_all.setEnabled(not busy and len(items) > 0)
        self.btn_remove.setEnabled(not busy and len(items) > 0)
        self.list_files.setEnabled(not busy)
        if busy:
            self.btn_batch_process.setEnabled(False)
            self.btn_group_compare.setEnabled(False)
        else:
            self._update_buttons_state(items)

    def _update_buttons_state(self, items: list[dict[str, Any]]) -> None:
        has_items = len(items) > 0
        self.btn_check_all.setEnabled(has_items)
        self.btn_remove.setEnabled(has_items)
        checked = set(self.checked_ids())
        checked_items = [it for it in items if str(it["id"]) in checked]
        has_eeg_checked = any(it.get("raw_eeg") is not None for it in checked_items)
        n_roi_checked = sum(1 for it in checked_items if it.get("roi_raw_data") is not None)
        self.btn_batch_process.setEnabled(has_eeg_checked)
        self.btn_group_compare.setEnabled(n_roi_checked >= 2)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        item_id = str(item.data(Qt.ItemDataRole.UserRole))
        if item_id:
            self.recording_activated.emit(item_id)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        item_id = str(item.data(Qt.ItemDataRole.UserRole))
        if item.checkState() == Qt.CheckState.Checked:
            self._checked_ids.add(item_id)
        else:
            self._checked_ids.discard(item_id)
        # Обновляем активность кнопок пакетных действий через пересчёт списка
        checked_count = len(self.checked_ids())
        self.btn_batch_process.setEnabled(checked_count > 0)
        self.btn_group_compare.setEnabled(checked_count >= 2)
        self.selection_changed.emit()

    def _toggle_check_all(self) -> None:
        total = self.list_files.count()
        if total == 0:
            return
        all_checked = len(self.checked_ids()) == total
        new_state = Qt.CheckState.Unchecked if all_checked else Qt.CheckState.Checked
        self.list_files.blockSignals(True)
        self._checked_ids.clear()
        for row in range(total):
            it = self.list_files.item(row)
            if it is not None:
                it.setCheckState(new_state)
                if new_state == Qt.CheckState.Checked:
                    self._checked_ids.add(str(it.data(Qt.ItemDataRole.UserRole)))
        self.list_files.blockSignals(False)
        checked_count = len(self.checked_ids())
        self.btn_batch_process.setEnabled(checked_count > 0)
        self.btn_group_compare.setEnabled(checked_count >= 2)
        self.selection_changed.emit()

    def _on_remove_clicked(self) -> None:
        cur = self.list_files.currentItem()
        if cur is None:
            return
        item_id = str(cur.data(Qt.ItemDataRole.UserRole))
        if item_id:
            self.remove_selected_requested.emit(item_id)