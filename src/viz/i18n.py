from __future__ import annotations

DK_RU: dict[str, str] = {
    "bankssts": "Борозда верхней височной извилины",
    "caudalanteriorcingulate": "Каудальная передняя поясная кора",
    "caudalmiddlefrontal": "Каудальная средняя лобная извилина",
    "cuneus": "Клин (затылочная доля)",
    "entorhinal": "Энторинальная кора",
    "frontalpole": "Лобный полюс",
    "fusiform": "Веретенообразная извилина",
    "inferiorparietal": "Нижняя теменная долька",
    "inferiortemporal": "Нижняя височная извилина",
    "insula": "Островковая кора",
    "isthmuscingulate": "Перешеек поясной извилины",
    "lateraloccipital": "Латеральная затылочная кора",
    "lateralorbitofrontal": "Латеральная орбитофронтальная кора",
    "lingual": "Язычная извилина",
    "medialorbitofrontal": "Медиальная орбитофронтальная кора",
    "middletemporal": "Средняя височная извилина",
    "paracentral": "Парацентральная долька",
    "parahippocampal": "Парагиппокампальная извилина",
    "parsopercularis": "Оперкулярная часть нижней лобной извилины",
    "parsorbitalis": "Орбитальная часть нижней лобной извилины",
    "parstriangularis": "Треугольная часть нижней лобной извилины",
    "pericalcarine": "Околошпорная кора",
    "postcentral": "Постцентральная извилина",
    "posteriorcingulate": "Задняя поясная кора",
    "precentral": "Прецентральная извилина",
    "precuneus": "Предклинье",
    "rostralanteriorcingulate": "Ростральная передняя поясная кора",
    "rostralmiddlefrontal": "Ростральная средняя лобная извилина",
    "superiorfrontal": "Верхняя лобная извилина",
    "superiorparietal": "Верхняя теменная долька",
    "superiortemporal": "Верхняя височная извилина",
    "supramarginal": "Надкраевая извилина",
    "temporalpole": "Височный полюс",
    "transversetemporal": "Поперечная височная извилина (Гешля)",
}

DK_EN: dict[str, str] = {
    "bankssts": "Banks of Superior Temporal Sulcus",
    "caudalanteriorcingulate": "Caudal Anterior Cingulate",
    "caudalmiddlefrontal": "Caudal Middle Frontal",
    "cuneus": "Cuneus",
    "entorhinal": "Entorhinal Cortex",
    "frontalpole": "Frontal Pole",
    "fusiform": "Fusiform Gyrus",
    "inferiorparietal": "Inferior Parietal",
    "inferiortemporal": "Inferior Temporal",
    "insula": "Insula",
    "isthmuscingulate": "Isthmus Cingulate",
    "lateraloccipital": "Lateral Occipital",
    "lateralorbitofrontal": "Lateral Orbitofrontal",
    "lingual": "Lingual Gyrus",
    "medialorbitofrontal": "Medial Orbitofrontal",
    "middletemporal": "Middle Temporal",
    "paracentral": "Paracentral Lobule",
    "parahippocampal": "Parahippocampal Gyrus",
    "parsopercularis": "Pars Opercularis",
    "parsorbitalis": "Pars Orbitalis",
    "parstriangularis": "Pars Triangularis",
    "pericalcarine": "Pericalcarine Cortex",
    "postcentral": "Postcentral Gyrus",
    "posteriorcingulate": "Posterior Cingulate",
    "precentral": "Precentral Gyrus",
    "precuneus": "Precuneus",
    "rostralanteriorcingulate": "Rostral Anterior Cingulate",
    "rostralmiddlefrontal": "Rostral Middle Frontal",
    "superiorfrontal": "Superior Frontal",
    "superiorparietal": "Superior Parietal",
    "superiortemporal": "Superior Temporal",
    "supramarginal": "Supramarginal Gyrus",
    "temporalpole": "Temporal Pole",
    "transversetemporal": "Transverse Temporal (Heschl)",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "app_title": {
        "ru": "NeuroViz Desktop — Анализ ЭЭГ и 3D-реконструкция sLORETA",
        "en": "NeuroViz Desktop — EEG Analysis & 3D sLORETA Reconstruction",
    },
    # Верхняя панель инструментов
    "tb_file_menu": {"ru": "Файл ▾", "en": "File ▾"},
    "tb_open_eeg": {"ru": "Открыть ЭЭГ (.set / .edf / .fif)", "en": "Open EEG (.set / .edf / .fif)"},
    "tb_open_npy": {"ru": "Открыть матрицу 68 зон (.npy)", "en": "Open 68-ROI Matrix (.npy)"},
    "tb_save_npy": {"ru": "Сохранить результат (.npy)", "en": "Save Result (.npy)"},
    "tb_reset": {"ru": "Сбросить сцену", "en": "Reset Scene"},
    "tb_sloreta": {"ru": "Рассчитать sLORETA", "en": "Compute sLORETA"},
    "tb_view_menu": {"ru": "Вид ▾", "en": "View ▾"},
    "tb_cam_front": {"ru": "Спереди", "en": "Front"},
    "tb_cam_back": {"ru": "Сзади", "en": "Back"},
    "tb_cam_top": {"ru": "Сверху", "en": "Top"},
    "tb_cam_left": {"ru": "Слева", "en": "Left"},
    "tb_cam_right": {"ru": "Справа", "en": "Right"},
    "tb_theme_light": {"ru": "Тема: Светлая", "en": "Theme: Light"},
    "tb_theme_dark": {"ru": "Тема: Тёмная", "en": "Theme: Dark"},
    "tb_lang": {"ru": "Язык: RU", "en": "Lang: EN"},
    # Статусы данных
    "eeg_not_loaded": {"ru": "ЭЭГ: файл не загружен", "en": "EEG: not loaded"},
    "roi_not_loaded": {"ru": "sLORETA (68 зон): не рассчитано", "en": "sLORETA (68 ROIs): not computed"},
    # Вкладки
    "tab_view": {"ru": "Обзор и 3D", "en": "View & 3D"},
    "tab_prep": {"ru": "Обработка", "en": "Preprocessing"},
    "tab_states": {"ru": "Состояния (ЗГ/ОГ)", "en": "States (EC/EO)"},
    # Вкладка Обзор и 3D
    "grp_layers": {"ru": "Слои 3D-модели", "en": "3D Model Layers"},
    "chk_scalp": {"ru": "Скальп (голова)", "en": "Scalp (head)"},
    "chk_electrodes": {"ru": "Электроды 10–20", "en": "10–20 Electrodes"},
    "chk_elec_labels": {"ru": "Подписи каналов", "en": "Channel labels"},
    "chk_lh": {"ru": "Левое полушарие", "en": "Left hemisphere"},
    "chk_rh": {"ru": "Правое полушарие", "en": "Right hemisphere"},
    "lbl_cmap": {"ru": "Палитра:", "en": "Colormap:"},
    "lbl_thresh": {"ru": "Порог очагов: {val}%", "en": "Activity threshold: {val}%"},
    "grp_top_rois": {"ru": "Топ-5 активных корковых зон", "en": "Top-5 Active Cortical Zones"},
    "tip_top_rois": {
        "ru": "Нажмите на зону, чтобы выделить её на 3D-модели и 2D-графике",
        "en": "Click a region to highlight it on the 3D brain and 2D plot",
    },
    "grp_top_elecs": {"ru": "Топ-5 активных электродов ЭЭГ", "en": "Top-5 Active EEG Electrodes"},
    "no_eeg_channels": {"ru": "Нет загруженных каналов ЭЭГ", "en": "No EEG channels loaded"},
    # Вкладка Обработка
    "grp_filters": {"ru": "Частотная фильтрация и референс", "en": "Frequency Filtering & Reference"},
    "lbl_lfreq": {"ru": "ФВЧ (нижняя):", "en": "High-pass:"},
    "lbl_hfreq": {"ru": "ФНЧ (верхняя):", "en": "Low-pass:"},
    "hz_suffix": {"ru": " Гц", "en": " Hz"},
    "chk_notch": {"ru": "Notch 50 Гц (сетевая наводка)", "en": "Notch 50 Hz (line noise)"},
    "chk_car": {"ru": "Средний референс CAR", "en": "Common Average Reference (CAR)"},
    "chk_ica": {"ru": "ICA + ICLabel (удаление артефактов)", "en": "ICA + ICLabel (artifact removal)"},
    "chk_zscore": {"ru": "Сглаживание и Z-score карты коры", "en": "Smoothing & Z-score cortex map"},
    "btn_clean": {"ru": "Применить очистку", "en": "Apply Preprocessing"},
    # Вкладка Состояния ЗГ / ОГ
    "grp_segmentation": {"ru": "Разметка интервалов (ЗГ / ОГ)", "en": "Interval Segmentation (EC / EO)"},
    "lbl_detect_mode": {"ru": "Способ поиска:", "en": "Detection mode:"},
    "mode_auto": {
        "ru": "Авто (метки файла или альфа-ритм)",
        "en": "Auto (file markers or alpha rhythm)",
    },
    "mode_events": {"ru": "По меткам событий файла", "en": "By file event markers"},
    "mode_alpha": {"ru": "По альфа-ритму (если меток нет)", "en": "Via alpha rhythm (unlabeled)"},
    "lbl_ec_event": {"ru": "Метка ЗГ:", "en": "EC marker:"},
    "lbl_eo_event": {"ru": "Метка ОГ:", "en": "EO marker:"},
    "btn_detect_states": {"ru": "Показать ЗГ / ОГ на графике", "en": "Show EC / EO on Plot"},
    "btn_clear_states": {"ru": "Скрыть", "en": "Hide"},
    "col_state": {"ru": "Состояние", "en": "State"},
    "col_start": {"ru": "Начало, с", "en": "Start, s"},
    "col_end": {"ru": "Конец, с", "en": "End, s"},
    "col_dur": {"ru": "Длит., с", "en": "Dur., s"},
    "state_ec_short": {"ru": "ЗГ (Закрытые)", "en": "EC (Closed)"},
    "state_eo_short": {"ru": "ОГ (Открытые)", "en": "EO (Open)"},
    "state_ec_badge": {"ru": "ЗГ · Закрытые глаза", "en": "EC · Eyes Closed"},
    "state_eo_badge": {"ru": "ОГ · Открытые глаза", "en": "EO · Eyes Open"},
    "grp_stats": {"ru": "Статистический отчёт (ЗГ vs ОГ)", "en": "Statistical Report (EC vs EO)"},
    "lbl_band": {"ru": "Частотный ритм:", "en": "Frequency band:"},
    "band_delta": {"ru": "Дельта (1–4 Гц)", "en": "Delta (1–4 Hz)"},
    "band_theta": {"ru": "Тета (4–8 Гц)", "en": "Theta (4–8 Hz)"},
    "band_alpha": {"ru": "Альфа (8–13 Гц)", "en": "Alpha (8–13 Hz)"},
    "band_beta1": {"ru": "Бета-1 (13–17 Гц)", "en": "Beta-1 (13–17 Hz)"},
    "band_beta2": {"ru": "Бета-2 (17–21 Гц)", "en": "Beta-2 (17–21 Hz)"},
    "band_beta3": {"ru": "Бета-3 (21–25 Гц)", "en": "Beta-3 (21–25 Hz)"},
    "band_beta4": {"ru": "Бета-4 (25–29 Гц)", "en": "Beta-4 (25–29 Hz)"},
    "btn_compare": {"ru": "Сравнить ЗГ и ОГ", "en": "Compare EC vs EO"},
    "state_hint_empty": {
        "ru": "Нажмите «Показать ЗГ / ОГ на графике» для разметки или «Сравнить ЗГ и ОГ» для расчёта таблицы.",
        "en": "Click 'Show EC / EO on Plot' to highlight intervals or 'Compare EC vs EO' for statistics.",
    },
    # Диалог отчёта сравнения ЗГ и ОГ
    "dlg_report_title": {
        "ru": "Отчёт сравнения: Закрытые (ЗГ) vs Открытые (ОГ) глаза",
        "en": "Comparison Report: Eyes Closed (EC) vs Eyes Open (EO)",
    },
    "dlg_col_roi": {"ru": "Корковая зона (атлас Десикана — Киллиани)", "en": "Cortical Region (Desikan-Killiany)"},
    "dlg_col_t": {"ru": "t-статистика", "en": "t-statistic"},
    "dlg_col_p": {"ru": "p-value", "en": "p-value"},
    "dlg_col_fdr": {"ru": "q (FDR)", "en": "q (FDR)"},
    "dlg_col_supp": {"ru": "Изменение мощности, %", "en": "Power Change, %"},
    "dlg_btn_tmap": {"ru": "Показать 3D-карту t-статистики", "en": "Show 3D t-statistic Map"},
    "dlg_btn_close": {"ru": "Закрыть", "en": "Close"},
    # Нижняя панель времени и 2D-график
    "btn_play": {"ru": "▶ Старт", "en": "▶ Play"},
    "btn_pause": {"ru": "⏸ Пауза", "en": "⏸ Pause"},
    "btn_prev_frame": {"ru": "◀ Кадр", "en": "◀ Frame"},
    "btn_next_frame": {"ru": "Кадр ▶", "en": "Frame ▶"},
    "btn_average": {"ru": "Среднее", "en": "Average"},
    "time_label": {"ru": "{t:.2f} с | Кадр {cur}/{tot}", "en": "{t:.2f} s | Frame {cur}/{tot}"},
    "time_avg": {"ru": "Среднее (RMS за запись)", "en": "Average (RMS across record)"},
    "time_tmap": {"ru": "Карта t-теста (ЗГ > ОГ)", "en": "t-test Map (EC > EO)"},
    "cursor_state_ec": {"ru": "Состояние у курсора: Закрытые глаза (ЗГ)", "en": "At cursor: Eyes Closed (EC)"},
    "cursor_state_eo": {"ru": "Состояние у курсора: Открытые глаза (ОГ)", "en": "At cursor: Eyes Open (EO)"},
    "cursor_state_none": {"ru": "Состояние у курсора: не размечено", "en": "At cursor: unlabeled"},
    "plot_mode": {"ru": "График:", "en": "Plot:"},
    "plot_mode_eeg": {"ru": "ЭЭГ-каналы", "en": "EEG Channels"},
    "plot_mode_roi": {"ru": "Топ ROI (sLORETA)", "en": "Top ROIs (sLORETA)"},
    "plot_mode_gfp": {"ru": "Огибающая активности", "en": "Activity Envelope"},
    "plot_win": {"ru": "Окно:", "en": "Window:"},
    "plot_win_all": {"ru": "Весь сигнал", "en": "Full record"},
    "plot_prev_win": {"ru": "◀ Окно", "en": "◀ Win"},
    "plot_next_win": {"ru": "Окно ▶", "en": "Win ▶"},
    "plot_axis_time": {"ru": "Время", "en": "Time"},
    "plot_axis_sec": {"ru": "с", "en": "s"},
    "legend_ec": {"ru": "■ ЗГ (Закрытые глаза)", "en": "■ EC (Eyes Closed)"},
    "legend_eo": {"ru": "■ ОГ (Открытые глаза)", "en": "■ EO (Eyes Open)"},
    "status_ready": {"ru": "Готово к работе", "en": "Ready"},
}


def tr(key: str, lang: str = "ru", **kwargs) -> str:
    lang_code = "en" if lang == "en" else "ru"
    entry = TRANSLATIONS.get(key)
    if entry is None:
        return key
    text = entry.get(lang_code, entry.get("ru", key))
    if kwargs:
        return text.format(**kwargs)
    return text


def translate_roi_name(label_name: str, lang: str = "ru", include_raw: bool = False) -> str:
    hemi_tag = ""
    base = label_name
    is_en = lang == "en"

    if label_name.endswith("-lh"):
        base = label_name[:-3]
        hemi_tag = " (L)" if is_en else " (Л)"
    elif label_name.endswith("-rh"):
        base = label_name[:-3]
        hemi_tag = " (R)" if is_en else " (П)"

    dictionary = DK_EN if is_en else DK_RU
    localized = dictionary.get(base, base)
    formatted = f"{localized}{hemi_tag}"
    if include_raw:
        return f"{formatted} [{label_name}]"
    return formatted