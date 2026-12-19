from __future__ import annotations

import inspect
from pathlib import Path
import traceback

import mne
import numpy as np
from PySide6.QtCore import QThread, Signal

from src.analysis.group_comparison import BAND_SPECS, compare_group_ec_eo
from src.analysis.state_comparison import (
    STATE_ALGORITHMS,
    analyze_single_recording_algorithm,
    auto_detect_ec_eo_from_signal,
    compare_ec_eo_states,
    extract_events_summary,
    guess_ec_eo_labels,
)
from src.connectivity.dynamic_graphs import (
    _build_mt_cache,
    compute_multitaper_snapshots,
    compute_recording_ai_features,
    extract_dynamic_dataset,
)
from src.connectivity.static_graphs import (
    compute_single_recording_graph,
    extract_clean_windows,
)
from src.inference import EEGStateAnalyzer, format_report
from src.io.loader import load_eeg_file, load_roi_npy
from src.models.trainer import train_brainnet_ensemble
from src.preprocessing.pipeline import preprocess_eeg
from src.preprocessing.signal_utils import extract_eeg_preview
from src.source_imaging.sloreta import compute_sloreta_rois
from src.viz.config import EXPECTED_ROI_COUNT


class _BaseWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(object)
    error = Signal(str)

    def _run_task(self) -> object:
        raise NotImplementedError

    def run(self) -> None:
        try:
            result = self._run_task()
            if not self.isInterruptionRequested():
                self.finished_ok.emit(result)
        except Exception as exc:
            details = traceback.format_exc()
            print(details)
            if not self.isInterruptionRequested():
                self.error.emit(f"{type(exc).__name__}: {exc}")


class LoadEEGWorker(_BaseWorker):
    def __init__(self, file_path: str | Path, max_preview_channels: int = 10, parent=None) -> None:
        super().__init__(parent)
        self.file_path = Path(file_path)
        self.max_preview_channels = max_preview_channels

    def _run_task(self) -> dict:
        self.progress.emit(f"EEG: {self.file_path.name}...")
        eeg_data = load_eeg_file(self.file_path)
        signals, ch_names, times = extract_eeg_preview(
            eeg_data, max_channels=self.max_preview_channels
        )
        is_raw = isinstance(eeg_data, mne.io.BaseRaw)
        duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0

        return {
            "path": self.file_path,
            "eeg_data": eeg_data,
            "signals": signals,
            "ch_names": ch_names,
            "times": times,
            "sfreq": float(eeg_data.info["sfreq"]),
            "duration_sec": duration_sec,
            "data_type": "Raw" if is_raw else f"Epochs ({len(eeg_data)})",
        }


class LoadROIWorker(_BaseWorker):
    def __init__(self, file_path: str | Path, expected_rois: int = EXPECTED_ROI_COUNT, parent=None) -> None:
        super().__init__(parent)
        self.file_path = Path(file_path)
        self.expected_rois = expected_rois

    def _run_task(self) -> dict:
        self.progress.emit(f"ROI: {self.file_path.name}...")
        roi_data = load_roi_npy(self.file_path, expected_rois=self.expected_rois)
        return {"path": self.file_path, "roi_data": roi_data}


class LoadMultipleEEGWorker(_BaseWorker):
    def __init__(
        self,
        file_paths: list[str | Path],
        max_preview_channels: int = 10,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.file_paths = [Path(p) for p in file_paths]
        self.max_preview_channels = max_preview_channels

    def _run_task(self) -> dict:
        loaded: list[dict] = []
        errors: list[str] = []
        total = len(self.file_paths)
        for idx, path in enumerate(self.file_paths, 1):
            if self.isInterruptionRequested():
                break
            self.progress.emit(f"Загрузка ЭЭГ ({idx}/{total}): {path.name}...")
            try:
                eeg_data = load_eeg_file(path)
                signals, ch_names, times = extract_eeg_preview(
                    eeg_data, max_channels=self.max_preview_channels
                )
                is_raw = isinstance(eeg_data, mne.io.BaseRaw)
                duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0
                loaded.append(
                    {
                        "path": path,
                        "eeg_data": eeg_data,
                        "signals": signals,
                        "ch_names": ch_names,
                        "times": times,
                        "sfreq": float(eeg_data.info["sfreq"]),
                        "duration_sec": duration_sec,
                        "data_type": "Raw" if is_raw else f"Epochs ({len(eeg_data)})",
                    }
                )
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
        if not loaded and errors:
            raise RuntimeError("Не удалось загрузить ни одного файла:\n" + "\n".join(errors))
        return {"items": loaded, "errors": errors}


class LoadMultipleROIWorker(_BaseWorker):
    def __init__(
        self,
        file_paths: list[str | Path],
        expected_rois: int = EXPECTED_ROI_COUNT,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.file_paths = [Path(p) for p in file_paths]
        self.expected_rois = expected_rois

    def _run_task(self) -> dict:
        loaded: list[dict] = []
        errors: list[str] = []
        total = len(self.file_paths)
        for idx, path in enumerate(self.file_paths, 1):
            if self.isInterruptionRequested():
                break
            self.progress.emit(f"Загрузка ROI ({idx}/{total}): {path.name}...")
            try:
                roi_data = load_roi_npy(path, expected_rois=self.expected_rois)
                loaded.append({"path": path, "roi_data": roi_data})
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
        if not loaded and errors:
            raise RuntimeError("Не удалось загрузить ни одного .npy файла:\n" + "\n".join(errors))
        return {"items": loaded, "errors": errors}


class PreprocessWorker(_BaseWorker):
    def __init__(
        self,
        eeg_data: mne.io.BaseRaw | mne.BaseEpochs,
        l_freq: float | None = 1.0,
        h_freq: float | None = 40.0,
        notch_freq: float | None = 50.0,
        use_car: bool = True,
        use_ica: bool = True,
        artifact_threshold: float = 0.80,
        max_preview_channels: int = 10,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.eeg_data = eeg_data
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.notch_freq = notch_freq
        self.use_car = use_car
        self.use_ica = use_ica
        self.artifact_threshold = artifact_threshold
        self.max_preview_channels = max_preview_channels

    def _run_task(self) -> dict:
        clean_data, report = preprocess_eeg(
            self.eeg_data,
            l_freq=self.l_freq,
            h_freq=self.h_freq,
            notch_freq=self.notch_freq,
            use_car=self.use_car,
            use_ica=self.use_ica,
            artifact_threshold=self.artifact_threshold,
        )
        signals, ch_names, times = extract_eeg_preview(
            clean_data, max_channels=self.max_preview_channels
        )
        return {
            "eeg_data": clean_data,
            "report": report,
            "signals": signals,
            "ch_names": ch_names,
            "times": times,
        }


class SloretaWorker(_BaseWorker):
    def __init__(
        self,
        eeg_data: mne.io.BaseRaw | mne.BaseEpochs,
        snr: float = 3.0,
        target_sfreq: float = 128.0,
        chunk_sec: float = 2.0,
        subjects_dir: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.eeg_data = eeg_data
        self.snr = snr
        self.target_sfreq = target_sfreq
        self.chunk_sec = chunk_sec
        self.subjects_dir = subjects_dir

    def _run_task(self) -> dict:
        self.progress.emit(f"sLORETA (SNR={self.snr:.1f}, {self.target_sfreq:.0f} Hz)...")
        return compute_sloreta_rois(
            self.eeg_data,
            subjects_dir=self.subjects_dir,
            snr=self.snr,
            target_sfreq=self.target_sfreq,
            chunk_sec=self.chunk_sec,
        )


class StateComparisonWorker(_BaseWorker):
    def __init__(
        self,
        roi_data: np.ndarray,
        sfreq: float,
        roi_names: list[str],
        ec_intervals: list[tuple[float, float]],
        eo_intervals: list[tuple[float, float]],
        fmin: float = 8.0,
        fmax: float = 13.0,
        band_label: str = "Альфа (8–13 Гц)",
        algorithm: str = "power",
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.roi_data = roi_data
        self.sfreq = sfreq
        self.roi_names = roi_names
        self.ec_intervals = ec_intervals
        self.eo_intervals = eo_intervals
        self.fmin = fmin
        self.fmax = fmax
        self.band_label = band_label
        self.algorithm = algorithm
        self.lang = lang

    def _run_task(self) -> dict:
        self.progress.emit(f"Расчёт сравнения ЗГ/ОГ ({self.algorithm})...")
        return compare_ec_eo_states(
            roi_data=self.roi_data,
            sfreq=self.sfreq,
            roi_names=self.roi_names,
            ec_intervals=self.ec_intervals,
            eo_intervals=self.eo_intervals,
            fmin=self.fmin,
            fmax=self.fmax,
            band_label=self.band_label,
            lang=self.lang,
            algorithm=self.algorithm,
        )


class SingleAlgorithmWorker(_BaseWorker):
    def __init__(
        self,
        roi_data: np.ndarray,
        sfreq: float,
        roi_names: list[str],
        algorithm: str = "power",
        intervals: list[tuple[float, float]] | None = None,
        fmin: float = 8.0,
        fmax: float = 13.0,
        band_label: str = "Альфа (8–13 Гц)",
        segment_label: str = "Вся запись",
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.roi_data = roi_data
        self.sfreq = float(sfreq)
        self.roi_names = roi_names
        self.algorithm = algorithm
        self.intervals = intervals
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.band_label = band_label
        self.segment_label = segment_label
        self.lang = lang

    def _run_task(self) -> dict:
        self.progress.emit(f"Расчёт алгоритма '{self.algorithm}' ({self.segment_label})...")
        return analyze_single_recording_algorithm(
            roi_data=self.roi_data,
            sfreq=self.sfreq,
            roi_names=self.roi_names,
            algorithm=self.algorithm,
            intervals=self.intervals,
            fmin=self.fmin,
            fmax=self.fmax,
            band_label=self.band_label,
            segment_label=self.segment_label,
            lang=self.lang,
        )


class BatchProcessSessionWorker(_BaseWorker):
    """Пакетная очистка + sLORETA + авторазметка ЗГ/ОГ для выбранных записей сессии."""

    def __init__(
        self,
        items: list[dict],
        l_freq: float | None = 1.0,
        h_freq: float | None = 40.0,
        notch_freq: float | None = 50.0,
        use_car: bool = True,
        use_ica: bool = True,
        run_preprocess: bool = True,
        run_sloreta: bool = True,
        force_recompute: bool = False,
        snr: float = 3.0,
        target_sfreq: float = 128.0,
        chunk_sec: float = 2.0,
        subjects_dir: Path | None = None,
        roi_names: list[str] | None = None,
        max_preview_channels: int = 10,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.items = items
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.notch_freq = notch_freq
        self.use_car = use_car
        self.use_ica = use_ica
        self.run_preprocess = run_preprocess
        self.run_sloreta = run_sloreta
        self.force_recompute = force_recompute
        self.snr = snr
        self.target_sfreq = target_sfreq
        self.chunk_sec = chunk_sec
        self.subjects_dir = subjects_dir
        self.roi_names = roi_names
        self.max_preview_channels = max_preview_channels

    def _run_task(self) -> dict:
        updates: dict[str, dict] = {}
        errors: list[str] = []
        total = len(self.items)

        for idx, item in enumerate(self.items, 1):
            if self.isInterruptionRequested():
                break
            item_id = str(item["id"])
            name = str(item["name"])
            raw_eeg = item.get("raw_eeg")
            clean_eeg = item.get("clean_eeg")
            roi_raw = item.get("roi_raw_data")
            roi_sfreq = float(item.get("roi_sfreq", self.target_sfreq))
            roi_names = list(item.get("roi_names") or self.roi_names or [])
            eeg_times = item.get("eeg_times")
            events_map = dict(item.get("events_map") or {})
            ec_iv = list(item.get("ec_intervals") or [])
            eo_iv = list(item.get("eo_intervals") or [])

            upd: dict = {}
            try:
                if self.run_preprocess and raw_eeg is not None and (clean_eeg is None or self.force_recompute):
                    self.progress.emit(f"[{idx}/{total}] Очистка ЭЭГ: {name}...")
                    clean_eeg, report = preprocess_eeg(
                        raw_eeg,
                        l_freq=self.l_freq,
                        h_freq=self.h_freq,
                        notch_freq=self.notch_freq,
                        use_car=self.use_car,
                        use_ica=self.use_ica,
                    )
                    signals, ch_names, eeg_times = extract_eeg_preview(
                        clean_eeg, max_channels=self.max_preview_channels
                    )
                    upd["clean_eeg"] = clean_eeg
                    upd["eeg_signals"] = signals
                    upd["eeg_ch_names"] = ch_names
                    upd["eeg_times"] = eeg_times
                    upd["prep_report"] = report

                src_eeg = clean_eeg if clean_eeg is not None else raw_eeg
                if self.run_sloreta and src_eeg is not None and (roi_raw is None or self.force_recompute):
                    self.progress.emit(f"[{idx}/{total}] Расчёт sLORETA: {name}...")
                    sl_res = compute_sloreta_rois(
                        src_eeg,
                        subjects_dir=self.subjects_dir,
                        snr=self.snr,
                        target_sfreq=self.target_sfreq,
                        chunk_sec=self.chunk_sec,
                    )
                    roi_raw = np.asarray(sl_res["roi_data"], dtype=np.float32)
                    roi_names = list(sl_res["roi_names"])
                    roi_sfreq = float(sl_res["sfreq"])
                    t0 = float(eeg_times[0]) if eeg_times is not None and len(eeg_times) > 0 else 0.0
                    roi_times = t0 + np.arange(roi_raw.shape[1], dtype=np.float64) / roi_sfreq
                    upd["roi_raw_data"] = roi_raw
                    upd["roi_names"] = roi_names
                    upd["roi_sfreq"] = roi_sfreq
                    upd["roi_times"] = roi_times

                if (not ec_iv or not eo_iv) and (src_eeg is not None or roi_raw is not None):
                    if not events_map and src_eeg is not None:
                        events_map = extract_events_summary(src_eeg)
                        upd["events_map"] = events_map
                    ec_key, eo_key = guess_ec_eo_labels(list(events_map.keys()))
                    if ec_key and eo_key and ec_key != eo_key:
                        ec_iv = list(events_map.get(ec_key, []))
                        eo_iv = list(events_map.get(eo_key, []))
                    if not ec_iv or not eo_iv:
                        t0 = float(eeg_times[0]) if eeg_times is not None and len(eeg_times) > 0 else 0.0
                        ec_iv, eo_iv = auto_detect_ec_eo_from_signal(
                            eeg_data=src_eeg,
                            roi_data=roi_raw,
                            roi_names=roi_names,
                            sfreq=roi_sfreq,
                            t_offset=t0,
                        )
                    if ec_iv or eo_iv:
                        upd["ec_intervals"] = ec_iv
                        upd["eo_intervals"] = eo_iv

                updates[item_id] = upd
            except Exception as exc:
                errors.append(f"{name}: {exc}")

        return {"updates": updates, "errors": errors}


class GroupComparisonWorker(_BaseWorker):
    """Фоновый расчёт парного группового сравнения ЗГ и ОГ по выбранным файлам."""

    def __init__(
        self,
        records: list[dict],
        roi_names: list[str],
        fmin: float = 8.0,
        fmax: float = 13.0,
        band_label: str = "Альфа (8–13 Гц)",
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.records = records
        self.roi_names = roi_names
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.band_label = band_label
        self.lang = lang

    def _run_task(self) -> dict:
        self.progress.emit(
            f"Групповое сравнение ЗГ/ОГ ({len(self.records)} записей, {self.band_label})..."
        )
        prepared: list[dict] = []
        for rec in self.records:
            ec_iv = list(rec.get("ec_intervals") or [])
            eo_iv = list(rec.get("eo_intervals") or [])
            if not ec_iv or not eo_iv:
                ec_iv, eo_iv = auto_detect_ec_eo_from_signal(
                    eeg_data=rec.get("eeg_data"),
                    roi_data=rec["roi_data"],
                    roi_names=self.roi_names,
                    sfreq=float(rec["sfreq"]),
                    t_offset=float(rec.get("t_offset", 0.0)),
                )
            prepared.append(
                {
                    "name": rec["name"],
                    "roi_data": rec["roi_data"],
                    "sfreq": float(rec["sfreq"]),
                    "t_offset": float(rec.get("t_offset", 0.0)),
                    "ec_intervals": ec_iv,
                    "eo_intervals": eo_iv,
                }
            )
        return compare_group_ec_eo(
            records=prepared,
            roi_names=self.roi_names,
            fmin=self.fmin,
            fmax=self.fmax,
            band_label=self.band_label,
            lang=self.lang,
        )


class GraphAnalysisWorker(_BaseWorker):
    def __init__(
        self,
        roi_data: np.ndarray,
        sfreq: float,
        roi_names: list[str],
        intervals: list[tuple[float, float]] | None = None,
        measure: str = "dwpli",
        band_id: str = "alpha",
        density: float = 0.20,
        top_edges_k: int = 40,
        include_dynamic: bool = True,
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.roi_data = roi_data
        self.sfreq = sfreq
        self.roi_names = roi_names
        self.intervals = intervals
        self.measure = measure
        self.band_id = band_id
        self.density = density
        self.top_edges_k = top_edges_k
        self.include_dynamic = include_dynamic
        self.lang = lang

    def _run_task(self) -> dict:
        self.progress.emit(f"Расчёт графа связности ({self.measure.upper()}, {self.band_id})...")
        res = compute_single_recording_graph(
            roi_data=self.roi_data,
            sfreq=self.sfreq,
            roi_names=self.roi_names,
            intervals=self.intervals,
            measure=self.measure,
            band_id=self.band_id,
            density=self.density,
            top_edges_k=self.top_edges_k,
            lang=self.lang,
        )

        res["dynamic_matrices"] = None
        res["dynamic_strengths"] = None
        res["dynamic_times"] = None

        if self.include_dynamic and self.measure.lower().strip() == "dwpli":
            band_spec = next((b for b in BAND_SPECS if b["id"] == self.band_id), None)
            if band_spec is not None:
                arr = np.asarray(self.roi_data, dtype=np.float32)
                n_roi, n_samples = int(arr.shape[0]), int(arr.shape[1])
                use_iv = (
                    [(0.0, float(n_samples) / float(self.sfreq))]
                    if not self.intervals
                    else [(float(a), float(b)) for a, b in self.intervals if float(b) > float(a)]
                )
                windows: list[tuple[int, int]] = []
                chosen_win = 4.0
                for cur_win in (4.0, 2.0):
                    windows, _ = extract_clean_windows(
                        n_samples=n_samples,
                        sfreq=self.sfreq,
                        intervals=use_iv,
                        win_sec=cur_win,
                        overlap=0.5,
                    )
                    if len(windows) >= 2:
                        chosen_win = cur_win
                        break

                if len(windows) >= 2:
                    self.progress.emit(f"Расчёт динамических снэпшотов A(t) ({len(windows)} окон)...")
                    triu_i, triu_j = np.triu_indices(n_roi, k=1)
                    rms = max(float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))), 1e-12)
                    mt_cfg = _build_mt_cache(self.sfreq, chosen_win, 1.0, 0.5, [band_spec])
                    dw_snaps, _, _ = compute_multitaper_snapshots(
                        arr, self.sfreq, windows, mt_cfg, triu_i, triu_j, rms, np.dtype("float32")
                    )
                    n_win = int(dw_snaps.shape[0])
                    dyn_mats = np.zeros((n_win, n_roi, n_roi), dtype=np.float32)
                    dyn_mats[:, triu_i, triu_j] = dw_snaps[:, 0, :]
                    dyn_mats[:, triu_j, triu_i] = dw_snaps[:, 0, :]
                    dyn_str = dyn_mats.sum(axis=2) / float(max(n_roi - 1, 1))
                    dyn_times = np.array(
                        [(w[0] + w[1]) * 0.5 / float(self.sfreq) for w in windows],
                        dtype=np.float32,
                    )
                    res["dynamic_matrices"] = dyn_mats
                    res["dynamic_strengths"] = dyn_str
                    res["dynamic_times"] = dyn_times

        return res


class BuildDynamicDatasetWorker(_BaseWorker):
    def __init__(
        self,
        manifest_path: str | Path,
        out_dir: str | Path,
        workers: int = 2,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.manifest_path = Path(manifest_path)
        self.out_dir = Path(out_dir)
        self.workers = int(max(1, workers))

    def _run_task(self) -> dict:
        self.progress.emit("Сборка динамического датасета (dwPLI + PSD + Россо)...")

        def _cb(cur: int, tot: int, msg: str) -> None:
            self.progress.emit(f"Датасет {cur}/{tot}: {msg}")

        npz_path = extract_dynamic_dataset(
            manifest_path=self.manifest_path,
            out_dir=self.out_dir,
            workers=self.workers,
            progress_cb=_cb,
        )
        return {"npz_path": npz_path}


class TrainModelWorker(_BaseWorker):
    def __init__(
        self,
        data_path: str | Path,
        out_path: str | Path,
        state: str = "EO",
        bands: str = "core5",
        use_psd_feat: bool = True,
        nl_features: list[str] | tuple[str, ...] = (),
        epochs: int = 80,
        holdout_subject: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.data_path = Path(data_path)
        self.out_path = Path(out_path)
        self.state = state
        self.bands = bands
        self.use_psd_feat = use_psd_feat
        self.nl_features = list(nl_features)
        self.epochs = int(epochs)
        self.holdout_subject = holdout_subject

    def _run_task(self) -> dict:
        self.progress.emit(
            f"Обучение MiniBrainNetCNN ({self.state}, {self.bands}, эпох={self.epochs})..."
        )

        def _cb(cur: int, tot: int, msg: str) -> None:
            self.progress.emit(f"Обучение {cur}/{tot}: {msg}")

        return train_brainnet_ensemble(
            data_path=self.data_path,
            out_path=self.out_path,
            state=self.state,
            bands=self.bands,
            use_psd_feat=self.use_psd_feat,
            nl_features=self.nl_features,
            epochs=self.epochs,
            holdout_subject=self.holdout_subject,
            progress_cb=_cb,
        )


def _format_one_vs_all_header(res: dict, focus_subject: str) -> str:
    subjects: list[str] = list(res["subjects"])
    if focus_subject not in subjects:
        return ""
    idx = subjects.index(focus_subject)
    g_mat = np.asarray(res["r_graph_matrix"], dtype=np.float64)
    m_mat = np.asarray(res["cos_macro_matrix"], dtype=np.float64)
    ranking = res["typicality"]
    rank_pos = next((i + 1 for i, r in enumerate(ranking) if r["subject"] == focus_subject), -1)
    rec = next((r for r in ranking if r["subject"] == focus_subject), None)

    others = [
        (subjects[j], float(g_mat[idx, j]), float(m_mat[idx, j]))
        for j in range(len(subjects))
        if j != idx
    ]
    others.sort(key=lambda x: x[1], reverse=True)

    lines = [
        "=" * 76,
        f"ФОКУС-КАРТОЧКА ИСПЫТУЕМОГО: {focus_subject} ({res['scope']})",
        "=" * 76,
    ]
    if rec is not None:
        lines.append(
            f"Типичность в группе: #{rank_pos} из {len(subjects)} | "
            f"ср. сходство графа r={rec['mean_r_graph']:+.3f} | "
            f"ср. сходство макро={rec['mean_cos_macro']:+.3f}"
        )
        lines.append(
            f"Ближайший сосед: {rec['nearest_graph']} (r={rec['nearest_graph_r']:+.3f}) | "
            f"Наиболее отличный: {rec['opposite_graph']} (r={rec['opposite_graph_r']:+.3f})"
        )
    lines.append("\nСходство со всеми участниками выборки (убывание по графу):")
    for subj, g_sim, m_sim in others:
        lines.append(f"  {subj:12s} | граф r={g_sim:+.3f} | макро cos={m_sim:+.3f}")
    lines.append("")
    return "\n".join(lines)


def _call_format_report(res: dict, in_train: bool | None = None) -> str:
    params = inspect.signature(format_report).parameters
    if "subject_in_train" in params:
        return format_report(res, subject_in_train=in_train)
    if "in_train" in params:
        return format_report(res, in_train=in_train)
    return format_report(res)


class DiagnosticsWorker(_BaseWorker):
    def __init__(
        self,
        model_path: str | Path,
        mode: str,
        npz_path: str | Path | None = None,
        roi_data: np.ndarray | None = None,
        sfreq: float = 128.0,
        intervals: list[tuple[float, float]] | None = None,
        recording_label: str = "Текущая запись",
        subject_a: str = "",
        subject_b: str = "",
        cond_a: str = "fon",
        cond_b: str = "own",
        compare_by_transition: bool = False,
        top_k: int = 8,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = Path(model_path)
        self.mode = mode
        self.npz_path = Path(npz_path) if npz_path is not None else None
        self.roi_data = roi_data
        self.sfreq = float(sfreq)
        self.intervals = intervals
        self.recording_label = recording_label
        self.subject_a = subject_a
        self.subject_b = subject_b
        self.cond_a = cond_a
        self.cond_b = cond_b
        self.compare_by_transition = bool(compare_by_transition)
        self.top_k = int(top_k)

    def _run_task(self) -> dict:
        self.progress.emit(f"Загрузка модели {self.model_path.name}...")
        analyzer = EEGStateAnalyzer(self.model_path)
        in_train: bool | None = None

        if self.mode == "current_recording":
            if self.roi_data is None:
                raise ValueError("Нет рассчитанной матрицы sLORETA для текущей записи.")
            self.progress.emit("Извлечение признаков (dwPLI + log-PSD + Россо) для текущей записи...")
            dw, ps, nl = compute_recording_ai_features(
                roi_data=self.roi_data,
                sfreq=self.sfreq,
                band_names=analyzer.band_names,
                intervals=self.intervals,
                nl_names=analyzer.nl_features or None,
            )
            res = analyzer.analyze_recording(
                dw, ps, label=self.recording_label, ref_cond="fon", top_k=self.top_k, nl=nl
            )
            in_train = False
            report_text = _call_format_report(res, in_train=in_train)

        elif self.mode == "single_npz":
            if self.npz_path is None:
                raise ValueError("Не указан путь к файлу dynamic_dwpli.npz.")
            self.progress.emit(f"Анализ записи {self.subject_a}:{self.cond_a}...")
            dw, ps, nl = analyzer.load_features_from_npz(self.npz_path, self.subject_a, self.cond_a)
            res = analyzer.analyze_recording(
                dw, ps, label=f"{self.subject_a}:{self.cond_a}", ref_cond="fon", top_k=self.top_k, nl=nl
            )
            in_train = self.subject_a in analyzer.train_subjects
            report_text = _call_format_report(res, in_train=in_train)

        elif self.mode == "transition":
            if self.npz_path is None:
                raise ValueError("Не указан путь к файлу dynamic_dwpli.npz.")
            self.progress.emit(f"Сравнение перехода {self.subject_a}: {self.cond_a} → {self.cond_b}...")
            dw_a, ps_a, nl_a = analyzer.load_features_from_npz(self.npz_path, self.subject_a, self.cond_a)
            dw_b, ps_b, nl_b = analyzer.load_features_from_npz(self.npz_path, self.subject_a, self.cond_b)
            res = analyzer.compare_recordings(
                dw_a, ps_a, dw_b, ps_b,
                name_a=f"{self.subject_a}:{self.cond_a}",
                name_b=f"{self.subject_a}:{self.cond_b}",
                transition_key=f"{self.cond_a}->{self.cond_b}",
                top_k=self.top_k,
                nl_a=nl_a,
                nl_b=nl_b,
            )
            in_train = self.subject_a in analyzer.train_subjects
            report_text = _call_format_report(res, in_train=in_train)

        elif self.mode == "pair_subjects":
            if self.npz_path is None:
                raise ValueError("Не указан путь к файлу dynamic_dwpli.npz.")
            self.progress.emit(f"Сравнение испытуемых {self.subject_a} vs {self.subject_b}...")
            if self.compare_by_transition:
                res = analyzer.compare_subjects(
                    self.npz_path, self.subject_a, self.subject_b,
                    transition=(self.cond_a, self.cond_b), top_k=self.top_k,
                )
            else:
                res = analyzer.compare_subjects(
                    self.npz_path, self.subject_a, self.subject_b,
                    cond=self.cond_a, top_k=self.top_k,
                )
            report_text = format_report(res)

        elif self.mode == "one_vs_all":
            if self.npz_path is None:
                raise ValueError("Не указан путь к файлу dynamic_dwpli.npz.")
            self.progress.emit(f"Сравнение {self.subject_a} со всей группой...")
            if self.compare_by_transition:
                res = analyzer.compare_all_subjects(
                    self.npz_path, transition=(self.cond_a, self.cond_b), top_k=6
                )
            else:
                res = analyzer.compare_all_subjects(
                    self.npz_path, cond=self.cond_a, top_k=6
                )
            header = _format_one_vs_all_header(res, self.subject_a)
            report_text = f"{header}\n{_call_format_report(res)}"

        elif self.mode == "cohort":
            if self.npz_path is None:
                raise ValueError("Не указан путь к файлу dynamic_dwpli.npz.")
            self.progress.emit("Групповой анализ всей когорты...")
            if self.compare_by_transition:
                res_all = analyzer.compare_all_subjects(
                    self.npz_path, transition=(self.cond_a, self.cond_b), top_k=6
                )
                res_coh = analyzer.analyze_cohort(self.npz_path, (self.cond_a, self.cond_b))
                res = {"mode": "cohort_bundle", "all_subjects": res_all, "cohort": res_coh}
                report_text = f"{_call_format_report(res_coh)}\n\n{_call_format_report(res_all)}"
            else:
                res = analyzer.compare_all_subjects(self.npz_path, cond=self.cond_a, top_k=6)
                report_text = _call_format_report(res)
        else:
            raise ValueError(f"Неизвестный режим диагностики: {self.mode}")

        return {
            "mode": self.mode,
            "result": res,
            "report_text": report_text,
            "in_train": in_train,
            "focus_subject": self.subject_a,
            "model_info": {
                "path": str(self.model_path),
                "version": analyzer.version,
                "state": analyzer.state,
                "band_set": analyzer.band_set,
                "use_psd_feat": analyzer.use_psd_feat,
                "nl_features": list(analyzer.nl_features),
            },
        }


def _pairwise_pearson(vecs: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(vecs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    xc = arr - arr.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    xn = np.divide(xc, np.where(norms > 1e-12, norms, 1.0))
    mat = np.clip(xn @ xn.T, -1.0, 1.0)
    np.fill_diagonal(mat, 1.0)
    return mat


def _pairwise_cosine(vecs: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(vecs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    xn = np.divide(arr, np.where(norms > 1e-12, norms, 1.0))
    mat = np.clip(xn @ xn.T, -1.0, 1.0)
    np.fill_diagonal(mat, 1.0)
    return mat


class SessionMultiDiagnosticsWorker(_BaseWorker):
    """
    Комплексный прогон 2, 3, 4+ выбранных файлов сессии через единый конвейер:
    авто-очистка + sLORETA → выбранный алгоритм → граф связности dwPLI → ИИ MiniBrainNetCNN
    → матрица сходства, рейтинг типичности и итоговый сравнительный отчёт.
    """

    def __init__(
        self,
        items: list[dict],
        mode: str = "session_all",
        focus_id: str = "",
        segment: str = "eo",
        auto_sloreta: bool = True,
        run_algorithm: bool = True,
        algorithm_id: str = "power",
        run_graph: bool = True,
        graph_band_id: str = "alpha",
        run_ai: bool = True,
        model_path: str | Path | None = None,
        prep_params: dict | None = None,
        roi_names: list[str] | None = None,
        subjects_dir: Path | None = None,
        lang: str = "ru",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.items = items
        self.mode = mode
        self.focus_id = focus_id
        self.segment = segment
        self.auto_sloreta = bool(auto_sloreta)
        self.run_algorithm = bool(run_algorithm)
        self.algorithm_id = algorithm_id
        self.run_graph = bool(run_graph)
        self.graph_band_id = graph_band_id
        self.run_ai = bool(run_ai)
        self.model_path = Path(model_path) if model_path is not None else None
        self.prep_params = dict(prep_params or {})
        self.roi_names = list(roi_names or [])
        self.subjects_dir = subjects_dir
        self.lang = lang

    def _run_task(self) -> dict:
        if len(self.items) < 2:
            raise ValueError("Выберите минимум 2 файла в панели «Сессия записей».")

        analyzer: EEGStateAnalyzer | None = None
        model_info: dict = {}
        if self.run_ai:
            if self.model_path is None or not self.model_path.exists():
                raise FileNotFoundError(f"Файл ИИ-модели не найден: {self.model_path}")
            self.progress.emit(f"Загрузка ИИ-модели {self.model_path.name}...")
            analyzer = EEGStateAnalyzer(self.model_path)
            model_info = {
                "path": str(self.model_path),
                "version": analyzer.version,
                "state": analyzer.state,
                "band_set": analyzer.band_set,
                "use_psd_feat": analyzer.use_psd_feat,
                "nl_features": list(analyzer.nl_features),
            }

        band_spec = next((b for b in BAND_SPECS if b["id"] == self.graph_band_id), BAND_SPECS[2])
        fmin_b, fmax_b = float(band_spec["fmin"]), float(band_spec["fmax"])
        band_label = str(band_spec["label_en" if self.lang == "en" else "label_ru"])
        seg_title = {"eo": "ОГ (открытые)", "ec": "ЗГ (закрытые)", "all": "Вся запись"}.get(
            self.segment, self.segment
        )

        session_updates: dict[str, dict] = {}
        file_results: list[dict] = []
        graph_vecs: list[np.ndarray] = []
        macro_rows: list[list[float]] = []
        node_strength_rows: list[np.ndarray] = []
        total = len(self.items)

        for idx, item in enumerate(self.items, 1):
            if self.isInterruptionRequested():
                break
            item_id = str(item["id"])
            name = str(item["name"])
            raw_eeg = item.get("raw_eeg")
            clean_eeg = item.get("clean_eeg")
            roi_raw = item.get("roi_raw_data")
            roi_sfreq = float(item.get("roi_sfreq", 128.0))
            roi_names = list(item.get("roi_names") or self.roi_names)
            eeg_times = item.get("eeg_times")
            events_map = dict(item.get("events_map") or {})
            ec_iv = list(item.get("ec_intervals") or [])
            eo_iv = list(item.get("eo_intervals") or [])
            upd: dict = {}

            if self.auto_sloreta and raw_eeg is not None:
                if clean_eeg is None:
                    self.progress.emit(f"[{idx}/{total}] Очистка ЭЭГ: {name}...")
                    clean_eeg, report = preprocess_eeg(
                        raw_eeg,
                        l_freq=self.prep_params.get("l_freq", 1.0),
                        h_freq=self.prep_params.get("h_freq", 40.0),
                        notch_freq=self.prep_params.get("notch_freq", 50.0),
                        use_car=bool(self.prep_params.get("use_car", True)),
                        use_ica=bool(self.prep_params.get("use_ica", True)),
                    )
                    signals, ch_names, eeg_times = extract_eeg_preview(clean_eeg, max_channels=10)
                    upd["clean_eeg"] = clean_eeg
                    upd["eeg_signals"] = signals
                    upd["eeg_ch_names"] = ch_names
                    upd["eeg_times"] = eeg_times
                    upd["prep_report"] = report

                src_eeg = clean_eeg if clean_eeg is not None else raw_eeg
                if roi_raw is None:
                    self.progress.emit(f"[{idx}/{total}] Расчёт sLORETA: {name}...")
                    sl_res = compute_sloreta_rois(
                        src_eeg,
                        subjects_dir=self.subjects_dir,
                        snr=3.0,
                        target_sfreq=128.0,
                        chunk_sec=2.0,
                    )
                    roi_raw = np.asarray(sl_res["roi_data"], dtype=np.float32)
                    roi_names = list(sl_res["roi_names"])
                    roi_sfreq = float(sl_res["sfreq"])
                    t0 = float(eeg_times[0]) if eeg_times is not None and len(eeg_times) > 0 else 0.0
                    roi_times = t0 + np.arange(roi_raw.shape[1], dtype=np.float64) / roi_sfreq
                    upd["roi_raw_data"] = roi_raw
                    upd["roi_names"] = roi_names
                    upd["roi_sfreq"] = roi_sfreq
                    upd["roi_times"] = roi_times

            if roi_raw is None:
                raise ValueError(
                    f"У файла «{name}» нет рассчитанной sLORETA. Включите галочку «Авто-обработка и sLORETA»."
                )

            # Определяем интервалы сегмента
            src_eeg = clean_eeg if clean_eeg is not None else raw_eeg
            used_seg = seg_title
            intervals: list[tuple[float, float]] | None = None
            if self.segment in ("ec", "eo"):
                if not ec_iv or not eo_iv:
                    if not events_map and src_eeg is not None:
                        events_map = extract_events_summary(src_eeg)
                        upd["events_map"] = events_map
                    ec_key, eo_key = guess_ec_eo_labels(list(events_map.keys()))
                    if ec_key and eo_key and ec_key != eo_key:
                        ec_iv = list(events_map.get(ec_key, []))
                        eo_iv = list(events_map.get(eo_key, []))
                    if not ec_iv or not eo_iv:
                        t0 = float(eeg_times[0]) if eeg_times is not None and len(eeg_times) > 0 else 0.0
                        ec_iv, eo_iv = auto_detect_ec_eo_from_signal(
                            eeg_data=src_eeg,
                            roi_data=roi_raw,
                            roi_names=roi_names,
                            sfreq=roi_sfreq,
                            t_offset=t0,
                        )
                    if ec_iv or eo_iv:
                        upd["ec_intervals"] = ec_iv
                        upd["eo_intervals"] = eo_iv
                cand = ec_iv if self.segment == "ec" else eo_iv
                if cand:
                    intervals = cand
                else:
                    used_seg = "Вся запись (авто-откат)"

            if upd:
                session_updates[item_id] = upd

            rec_entry: dict = {
                "id": item_id,
                "name": name,
                "segment_used": used_seg,
            }
            macro_vec: list[float] = []
            sim_vec_parts: list[np.ndarray] = []
            algo_map_3d: np.ndarray | None = None

            # 1) Выбранный алгоритм (спектр / энтропия / Россо)
            if self.run_algorithm:
                self.progress.emit(f"[{idx}/{total}] Алгоритм ({self.algorithm_id}): {name}...")
                a_res = analyze_single_recording_algorithm(
                    roi_data=roi_raw,
                    sfreq=roi_sfreq,
                    roi_names=roi_names,
                    algorithm=self.algorithm_id,
                    intervals=intervals,
                    fmin=fmin_b,
                    fmax=fmax_b,
                    band_label=band_label,
                    segment_label=used_seg,
                    lang=self.lang,
                )
                raw_vals = a_res.get("values_mean")
                if raw_vals is None:
                    raw_vals = a_res.get("map_3d", a_res.get("values", np.zeros(len(roi_names) or 68)))
                algo_map = np.nan_to_num(
                    np.asarray(raw_vals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
                ).reshape(-1)
                algo_map_3d = algo_map.astype(np.float32)
                g_mean = float(a_res.get("global_mean", float(np.mean(algo_map)) if algo_map.size else 0.0))
                g_std = float(a_res.get("global_std", float(np.std(algo_map)) if algo_map.size else 0.0))

                rows = a_res.get("rows") or []
                top_row = rows[0] if rows else {}
                top_roi = str(
                    top_row.get("loc_name")
                    or top_row.get("roi_ru")
                    or top_row.get("roi_name")
                    or top_row.get("name")
                    or top_row.get("roi")
                    or ""
                )
                top_val = float(top_row.get("mean", top_row.get("value", top_row.get("score", 0.0))))
                if not top_roi and algo_map.size == len(roi_names) and roi_names:
                    best_i = int(np.argmax(algo_map))
                    top_roi = roi_names[best_i]
                    top_val = float(algo_map[best_i])

                algo_spec = next((s for s in STATE_ALGORITHMS if s["id"] == self.algorithm_id), {})
                lbl_k = "label_en" if self.lang == "en" else "label_ru"
                algo_label = str(
                    a_res.get("algo_label")
                    or a_res.get("algorithm_label")
                    or algo_spec.get(lbl_k)
                    or self.algorithm_id
                )
                algo_unit = str(
                    a_res.get("metric_unit")
                    or a_res.get("unit")
                    or a_res.get("units")
                    or algo_spec.get("unit", "")
                    or ""
                )

                rec_entry["algo"] = {
                    "id": self.algorithm_id,
                    "label": algo_label,
                    "unit": algo_unit,
                    "global_mean": g_mean,
                    "global_std": g_std,
                    "top_roi": top_roi,
                    "top_val": top_val,
                }
                macro_vec.append(g_mean)
                if not self.run_ai and not self.run_graph and algo_map.size:
                    sim_vec_parts.append(algo_map)

            # 2) Граф связности (dwPLI)
            g_node_str: np.ndarray | None = None
            if self.run_graph:
                self.progress.emit(f"[{idx}/{total}] Граф связности dwPLI ({self.graph_band_id}): {name}...")
                g_res = compute_single_recording_graph(
                    roi_data=roi_raw,
                    sfreq=roi_sfreq,
                    roi_names=roi_names,
                    intervals=intervals,
                    measure="dwpli",
                    band_id=self.graph_band_id,
                    density=0.20,
                    top_edges_k=10,
                    lang=self.lang,
                )
                gm = g_res["global_metrics"]
                top_e = g_res["top_edges"][0] if g_res.get("top_edges") else None
                if isinstance(top_e, dict):
                    e_a = top_e.get("loc_i") or top_e.get("raw_i") or top_e.get("roi_i_name") or "?"
                    e_b = top_e.get("loc_j") or top_e.get("raw_j") or top_e.get("roi_j_name") or "?"
                    top_edge_str = f"{e_a} ↔ {e_b} ({float(top_e.get('weight', 0.0)):.3f})"
                else:
                    top_edge_str = "—"
                rec_entry["graph"] = {
                    "band_id": self.graph_band_id,
                    "band_label": band_label,
                    "mean_conn": float(gm["mean_conn"]),
                    "global_efficiency": float(gm["global_efficiency"]),
                    "mean_clustering": float(gm["mean_clustering"]),
                    "top_edge": top_edge_str,
                }
                g_node_str = np.asarray(g_res["node_strength"], dtype=np.float32)
                macro_vec.extend([
                    float(gm["mean_conn"]),
                    float(gm["global_efficiency"]),
                    float(gm["mean_clustering"]),
                ])
                if not self.run_ai:
                    mat_g = np.asarray(g_res["matrix"], dtype=np.float64)
                    iu, ju = np.triu_indices(mat_g.shape[0], k=1)
                    sim_vec_parts.append(mat_g[iu, ju])

            # 3) Нейросеть MiniBrainNetCNN
            if self.run_ai and analyzer is not None:
                self.progress.emit(f"[{idx}/{total}] ИИ-анализ MiniBrainNetCNN: {name}...")
                dw, ps, nl = compute_recording_ai_features(
                    roi_data=roi_raw,
                    sfreq=roi_sfreq,
                    band_names=analyzer.band_names,
                    intervals=intervals,
                    nl_names=analyzer.nl_features or None,
                )
                ai_res = analyzer.analyze_recording(
                    dw, ps, label=name, ref_cond="fon", top_k=5, nl=nl
                )
                rec_entry["ai"] = {
                    "predicted_state": ai_res["predicted_state"],
                    "confidence": float(ai_res["confidence"]),
                    "probs": dict(ai_res["probs"]),
                    "p_active": float(ai_res["active_vs_fon"]["p_active"]),
                    "p_fon": float(ai_res["active_vs_fon"]["p_fon"]),
                    "global_dwpli": float(ai_res["indices"]["global_dwpli"]["value"]),
                    "global_dwpli_pct": ai_res["indices"]["global_dwpli"]["percentile"],
                    "occ_alpha_dwpli": float(ai_res["indices"]["occipital_alpha_dwpli"]["value"]),
                    "hemi_asym": float(ai_res["indices"]["hemi_asym_dwpli"]["value"]),
                    "faa": float(ai_res["indices"]["frontal_alpha_asymmetry"]["value"]),
                    "narrative": ai_res["narrative"],
                }
                sim_vec_parts.append(np.asarray(dw, dtype=np.float64).reshape(-1))
                macro_vec.extend([
                    float(ai_res["active_vs_fon"]["p_active"]),
                    float(ai_res["indices"]["global_dwpli"]["value"]),
                    float(ai_res["indices"]["inter_intra_ratio"]["value"]),
                    float(ai_res["indices"]["hemi_asym_dwpli"]["value"]),
                    float(ai_res["indices"]["frontal_alpha_asymmetry"]["value"]),
                    float(ai_res["indices"]["occipital_alpha_dwpli"]["value"]),
                ])
                if g_node_str is None:
                    _, mat_ai = analyzer._to_edges_and_mat(dw)
                    g_node_str = mat_ai.mean(axis=0).sum(axis=1) / float(max(mat_ai.shape[1] - 1, 1))

            if g_node_str is None:
                g_node_str = (
                    algo_map_3d
                    if algo_map_3d is not None
                    else np.zeros(len(roi_names) or 68, dtype=np.float32)
                )

            node_strength_rows.append(g_node_str)
            graph_vecs.append(
                np.concatenate(sim_vec_parts) if sim_vec_parts else g_node_str.astype(np.float64)
            )
            macro_rows.append(macro_vec if macro_vec else [0.0])
            file_results.append(rec_entry)

        # Попарные матрицы сходства (N x N)
        n = len(file_results)
        names = [r["name"] for r in file_results]
        ids = [r["id"] for r in file_results]

        g_mat = _pairwise_pearson(np.vstack(graph_vecs))
        m_arr = np.asarray(macro_rows, dtype=np.float64)
        m_sd = m_arr.std(axis=0, keepdims=True)
        m_z = (m_arr - m_arr.mean(axis=0, keepdims=True)) / np.where(m_sd > 1e-12, m_sd, 1.0)
        m_mat = _pairwise_cosine(m_z)

        iu, ju = np.triu_indices(n, k=1)
        pairs: list[dict] = []
        for i, j in zip(iu, ju):
            pairs.append({
                "file_a": names[i],
                "file_b": names[j],
                "r_graph": round(float(g_mat[i, j]), 4),
                "cos_macro": round(float(m_mat[i, j]), 4),
            })
        pairs.sort(key=lambda x: x["r_graph"], reverse=True)

        typicality: list[dict] = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            other_idx = np.where(mask)[0]
            r_row = g_mat[i, mask]
            m_row = m_mat[i, mask]
            nn_i = int(other_idx[int(np.argmax(r_row))])
            op_i = int(other_idx[int(np.argmin(r_row))])
            rec = {
                "id": ids[i],
                "name": names[i],
                "mean_r_graph": round(float(r_row.mean()), 4),
                "mean_cos_macro": round(float(m_row.mean()), 4),
                "nearest": names[nn_i],
                "nearest_r": round(float(g_mat[i, nn_i]), 4),
                "farthest": names[op_i],
                "farthest_r": round(float(g_mat[i, op_i]), 4),
            }
            file_results[i]["mean_r_graph"] = rec["mean_r_graph"]
            typicality.append(rec)
        typicality.sort(key=lambda x: x["mean_r_graph"], reverse=True)

        # Фокус-карточка (если выбран режим "один против остальных") и 3D-карта
        focus_name = ""
        focus_comparisons: list[dict] = []
        ns_mat = np.vstack(node_strength_rows)  # (N, 68)
        if self.mode == "session_one_vs_all" and self.focus_id in ids:
            f_idx = ids.index(self.focus_id)
            focus_name = names[f_idx]
            others_mean_ns = np.delete(ns_mat, f_idx, axis=0).mean(axis=0)
            map_3d = np.abs(ns_mat[f_idx] - others_mean_ns).astype(np.float32)
            map_3d_label = f"Отличие {focus_name} от остальных"
            for j in range(n):
                if j == f_idx:
                    continue
                row_cmp = {
                    "name": names[j],
                    "r_graph": round(float(g_mat[f_idx, j]), 4),
                    "cos_macro": round(float(m_mat[f_idx, j]), 4),
                }
                if "ai" in file_results[f_idx] and "ai" in file_results[j]:
                    row_cmp["delta_active_pp"] = round(
                        (file_results[j]["ai"]["p_active"] - file_results[f_idx]["ai"]["p_active"]) * 100.0, 1
                    )
                    row_cmp["state_other"] = file_results[j]["ai"]["predicted_state"]
                if "graph" in file_results[f_idx] and "graph" in file_results[j]:
                    row_cmp["delta_eff"] = round(
                        file_results[j]["graph"]["global_efficiency"] - file_results[f_idx]["graph"]["global_efficiency"],
                        4,
                    )
                if "algo" in file_results[f_idx] and "algo" in file_results[j]:
                    row_cmp["delta_algo"] = round(
                        file_results[j]["algo"]["global_mean"] - file_results[f_idx]["algo"]["global_mean"],
                        4,
                    )
                focus_comparisons.append(row_cmp)
            focus_comparisons.sort(key=lambda x: x["r_graph"], reverse=True)
        else:
            map_3d = ns_mat.mean(axis=0).astype(np.float32)
            map_3d_label = f"Средняя связность группы (N={n})"

        # Понятное словесное резюме
        med_r = float(np.median(g_mat[iu, ju]))
        top_sim = pairs[0]
        top_diff = pairs[-1]
        narr_parts: list[str] = [
            f"Выполнен комплексный анализ {n} записей сессии (сегмент: {seg_title}). "
            f"Медианное сходство корковых графов между файлами составило r = {med_r:+.3f}."
        ]
        if n >= 2:
            narr_parts.append(
                f"Наиболее похожая пара: «{top_sim['file_a']}» и «{top_sim['file_b']}» (r = {top_sim['r_graph']:+.3f}); "
                f"наиболее различающаяся пара: «{top_diff['file_a']}» и «{top_diff['file_b']}» (r = {top_diff['r_graph']:+.3f})."
            )
        if focus_name and focus_comparisons:
            best_f = focus_comparisons[0]
            worst_f = focus_comparisons[-1]
            narr_parts.append(
                f"Для опорного файла «{focus_name}» ближайшей записью является «{best_f['name']}» (r = {best_f['r_graph']:+.3f}), "
                f"а сильнее всего отличается «{worst_f['name']}» (r = {worst_f['r_graph']:+.3f})."
            )
        else:
            narr_parts.append(
                f"Ближе всего к среднему профилю выборки запись «{typicality[0]['name']}» (ср. r = {typicality[0]['mean_r_graph']:+.3f}), "
                f"наиболее индивидуальная — «{typicality[-1]['name']}» (ср. r = {typicality[-1]['mean_r_graph']:+.3f})."
            )
        if self.run_ai:
            ai_states = {}
            for r in file_results:
                st = r["ai"]["predicted_state"]
                ai_states[st] = ai_states.get(st, 0) + 1
            st_str = ", ".join(f"{k}: {v}" for k, v in ai_states.items())
            most_act = max(file_results, key=lambda r: r["ai"]["p_active"])
            most_rest = min(file_results, key=lambda r: r["ai"]["p_active"])
            narr_parts.append(
                f"Оценка нейросети MiniBrainNetCNN — распределение состояний: {st_str}. "
                f"Наибольший индекс активной вовлечённости у «{most_act['name']}» ({most_act['ai']['p_active']*100:.1f}%), "
                f"наиболее спокойный профиль у «{most_rest['name']}» ({most_rest['ai']['p_active']*100:.1f}%)."
            )
        narrative = " ".join(narr_parts)

        # Текстовый отчёт (для вкладки «Технический текст» и экспорта .txt)
        t_lines = [
            "=" * 78,
            f"КОМПЛЕКСНОЕ СРАВНЕНИЕ ЗАПИСЕЙ СЕССИИ (N={n}, сегмент: {seg_title})",
            "=" * 78,
            narrative,
            "",
            "СВОДКА ПО КАЖДОМУ ФАЙЛУ:",
        ]
        for r in file_results:
            bits = [f"ср. r={r['mean_r_graph']:+.3f}"]
            if "ai" in r:
                bits.append(
                    f"ИИ: {r['ai']['predicted_state']} ({r['ai']['confidence']*100:.1f}%), акт.={r['ai']['p_active']*100:.1f}%"
                )
            if "graph" in r:
                bits.append(
                    f"dwPLI={r['graph']['mean_conn']:.4f}, eff={r['graph']['global_efficiency']:.3f}, clust={r['graph']['mean_clustering']:.3f}"
                )
            if "algo" in r:
                bits.append(f"{r['algo']['id']}={r['algo']['global_mean']:.3f} {r['algo']['unit']}")
            t_lines.append(f"  • {r['name']:24s} | " + " | ".join(bits))

        t_lines.append("\nПОПАРНОЕ СХОДСТВО (убывание по графу r):")
        for p in pairs:
            t_lines.append(
                f"  {p['file_a']:22s} <-> {p['file_b']:22s} | r_граф={p['r_graph']:+.3f} | cos_макро={p['cos_macro']:+.3f}"
            )

        res_dict = {
            "mode": "session_multi",
            "submode": self.mode,
            "focus_name": focus_name,
            "segment": seg_title,
            "n_files": n,
            "names": names,
            "files": file_results,
            "pairs": pairs,
            "typicality": typicality,
            "focus_comparisons": focus_comparisons,
            "r_graph_matrix": [[round(float(v), 4) for v in row] for row in g_mat],
            "cos_macro_matrix": [[round(float(v), 4) for v in row] for row in m_mat],
            "median_r_graph": round(med_r, 4),
            "narrative": narrative,
            "pipeline": {
                "algorithm_id": self.algorithm_id if self.run_algorithm else None,
                "graph_band_id": self.graph_band_id if self.run_graph else None,
                "graph_band_label": band_label if self.run_graph else None,
                "used_ai": self.run_ai,
            },
        }

        return {
            "mode": self.mode,
            "result": res_dict,
            "report_text": "\n".join(t_lines),
            "in_train": False if self.run_ai else None,
            "focus_subject": focus_name,
            "model_info": model_info,
            "session_updates": session_updates,
            "map_3d": map_3d,
            "map_3d_label": map_3d_label,
        }