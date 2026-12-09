from __future__ import annotations

from src.viz.i18n import DK_RU, translate_roi_name

DEFAULT_ELECTRODES: list[str] = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]

AVAILABLE_COLORMAPS: list[str] = [
    "inferno",
    "hot",
    "plasma",
    "magma",
    "turbo",
    "viridis",
]

DEFAULT_SFREQ: float = 128.0
EXPECTED_ROI_COUNT: int = 68


def get_ordered_roi_names() -> list[str]:
    """Возвращает 68 имён корковых зон в точном алфавитном порядке."""
    names = [f"{region}-{hemi}" for region in DK_RU for hemi in ("lh", "rh")]
    return sorted(names)


__all__ = [
    "DK_RU",
    "DEFAULT_ELECTRODES",
    "AVAILABLE_COLORMAPS",
    "DEFAULT_SFREQ",
    "EXPECTED_ROI_COUNT",
    "get_ordered_roi_names",
    "translate_roi_name",
]