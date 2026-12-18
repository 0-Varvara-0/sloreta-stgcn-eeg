from __future__ import annotations

import re
import sys
from pathlib import Path

import mne
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.io.loader import load_eeg_file  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
CONDITIONS = ("fon", "other", "own")


def extract_subject_id(stem: str, cond: str) -> str:
    """Выделяет ID испытуемого, например Co_y6_016st_fon1 -> Co_y6_016st."""
    pattern = rf"[_-]+{re.escape(cond)}\d*$"
    return re.sub(pattern, "", stem, flags=re.IGNORECASE)


def get_events_counts(eeg_data: mne.io.BaseRaw | mne.BaseEpochs) -> dict[str, int]:
    counts: dict[str, int] = {}
    if isinstance(eeg_data, mne.io.BaseRaw):
        for desc in eeg_data.annotations.description:
            name = str(desc).strip()
            if name:
                counts[name] = counts.get(name, 0) + 1
    elif isinstance(eeg_data, mne.BaseEpochs):
        inv_id = {code: name for name, code in eeg_data.event_id.items()}
        for row in eeg_data.events:
            name = inv_id.get(int(row[2]), f"Event_{int(row[2])}")
            counts[name] = counts.get(name, 0) + 1
    return counts


def main() -> None:
    print(f"Проект: {PROJECT_ROOT}")
    print(f"Папка data: {DATA_DIR} (существует: {DATA_DIR.exists()})\n")

    if not DATA_DIR.exists():
        print("ОШИБКА: папка data/ не найдена.")
        return

    print("Содержимое data/:", sorted(p.name for p in DATA_DIR.iterdir()))
    raw_dir = DATA_DIR / "raw"
    if raw_dir.exists():
        raw_items = sorted(p.name for p in raw_dir.iterdir())
        print(f"Внимание! data/raw ещё существует ({len(raw_items)} элементов): {raw_items[:20]}")
    print("-" * 90)

    subjects_by_cond: dict[str, set[str]] = {}
    ch_sets: dict[tuple[str, ...], list[str]] = {}
    sfreqs: set[float] = set()
    ok_count = 0
    err_count = 0

    for cond in CONDITIONS:
        cond_dir = DATA_DIR / cond
        print(f"\n=== Папка: {cond} ({cond_dir}) ===")
        if not cond_dir.exists():
            print("  ОШИБКА: папка не найдена!")
            continue

        all_files = sorted(cond_dir.iterdir())
        set_files = [p for p in all_files if p.suffix.lower() == ".set"]
        fdt_files = [p for p in all_files if p.suffix.lower() == ".fdt"]
        set_stems_exact = {p.stem for p in set_files}
        set_stems_lower = {p.stem.lower() for p in set_files}

        print(f"  Найдено .set: {len(set_files)} | .fdt: {len(fdt_files)}")
        for fdt in fdt_files:
            if fdt.stem not in set_stems_exact:
                if fdt.stem.lower() in set_stems_lower:
                    print(f"  ПРЕДУПРЕЖДЕНИЕ (регистр!): {fdt.name} не совпадает по регистру с .set")
                else:
                    print(f"  ПРЕДУПРЕЖДЕНИЕ: лишний .fdt без пары .set -> {fdt.name}")

        subj_set: set[str] = set()
        for set_path in set_files:
            subj_id = extract_subject_id(set_path.stem, cond)
            subj_set.add(subj_id)
            fdt_pair = set_path.with_suffix(".fdt")
            fdt_mark = " [+fdt]" if fdt_pair.exists() else ""

            try:
                inst = load_eeg_file(set_path)
                is_raw = isinstance(inst, mne.io.BaseRaw)
                kind = "Raw" if is_raw else f"Epochs({len(inst)})"
                sfreq = float(inst.info["sfreq"])
                sfreqs.add(round(sfreq, 3))

                eeg_picks = mne.pick_types(inst.info, eeg=True, exclude=[])
                eeg_names = tuple(inst.ch_names[i] for i in eeg_picks)
                ch_sets.setdefault(eeg_names, []).append(f"{cond}/{set_path.name}")

                has_montage = inst.get_montage() is not None
                data = inst.get_data(picks=eeg_picks) if len(eeg_picks) > 0 else inst.get_data()
                n_nan = int(np.isnan(data).sum())
                n_inf = int(np.isinf(data).sum())
                max_abs = float(np.nanmax(np.abs(data))) if data.size > 0 else 0.0

                if is_raw:
                    dur = float(inst.times[-1] - inst.times[0]) if len(inst.times) > 1 else 0.0
                else:
                    dur = float(len(inst) * (inst.times[-1] - inst.times[0])) if len(inst.times) > 1 else 0.0

                events = get_events_counts(inst)
                ev_str = ", ".join(f"{k}:{v}" for k, v in list(events.items())[:8]) or "нет"

                bad_flags = []
                if n_nan or n_inf:
                    bad_flags.append(f"NaN={n_nan},Inf={n_inf}")
                if not has_montage:
                    bad_flags.append("НЕТ МОНТАЖА")
                if max_abs == 0:
                    bad_flags.append("НУЛЕВОЙ СИГНАЛ")
                flag_str = f"  !! {'; '.join(bad_flags)}" if bad_flags else ""

                print(
                    f"  OK  {set_path.name}{fdt_mark} | subj={subj_id} | {kind} | "
                    f"{len(eeg_picks)}/{len(inst.ch_names)} ch | {sfreq:.1f} Hz | "
                    f"{dur:.1f} s | max={max_abs:.2e} | events: {ev_str}{flag_str}"
                )
                ok_count += 1
            except Exception as exc:
                print(f"  ERR {set_path.name}{fdt_mark} -> {type(exc).__name__}: {exc}")
                err_count += 1

        subjects_by_cond[cond] = subj_set

    print("\n" + "=" * 90)
    print(f"ИТОГО: успешно загружено {ok_count}, ошибок {err_count}")
    print(f"Частоты дискретизации: {sorted(sfreqs)}")
    print(f"Вариантов наборов ЭЭГ-каналов: {len(ch_sets)}")
    if len(ch_sets) > 1:
        for idx, (names, files) in enumerate(ch_sets.items(), 1):
            print(f"  Набор #{idx} ({len(names)} ch, {len(files)} файлов): {list(names[:10])}... | пример: {files[0]}")
    elif len(ch_sets) == 1:
        names = next(iter(ch_sets))
        print(f"  Все файлы имеют одинаковые {len(names)} каналов: {list(names)}")

    print("\nСверка ID испытуемых по папкам:")
    all_subj = set().union(*subjects_by_cond.values()) if subjects_by_cond else set()
    for cond in CONDITIONS:
        s = subjects_by_cond.get(cond, set())
        missing = sorted(all_subj - s)
        print(f"  {cond}: {len(s)} шт. | отсутствуют: {missing if missing else 'нет'}")

    if ok_count > 0 and err_count == 0:
        print("\nПроверка пройдена: все прочитанные файлы открываются без ошибок.")


if __name__ == "__main__":
    main()