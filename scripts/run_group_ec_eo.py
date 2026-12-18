from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.group_comparison import run_group_ec_eo_comparison  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Парное групповое сравнение ЗГ (S 1) vs ОГ (S 2) по 68 зонам sLORETA"
    )
    parser.add_argument("--cond", default="fon", help="Условие из manifest.json (fon, other, own)")
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "data" / "processed" / "manifest.json"),
        help="Путь к manifest.json",
    )
    parser.add_argument(
        "--max-block-sec",
        type=float,
        default=None,
        help="Опциональное ограничение длительности блока (напр. 120 для проверки Co_y6_009)",
    )
    parser.add_argument("--top", type=int, default=12, help="Сколько топ-зон печатать для альфа-ритма")
    args = parser.parse_args()

    res = run_group_ec_eo_comparison(
        manifest_path=args.manifest,
        condition=args.cond,
        project_root=PROJECT_ROOT,
        max_block_sec=args.max_block_sec,
        lang="ru",
    )

    n_subj = res["n_subjects"]
    print(f"=== QC матриц sLORETA | условие: {args.cond} | N = {n_subj} ===")
    print(
        f"{'Subject':<12} {'Win EC/EO':>10} {'Sec EC/EO':>13} {'ICA':>4} "
        f"{'RMS':>10} {'p99 |x|':>10} {'x/med':>7} {'neg%':>6}  Flags"
    )
    print("-" * 92)
    for s in res["subjects"]:
        qc = s["qc"]
        flags = []
        if qc["is_scale_outlier"]:
            flags.append("SCALE_OUTLIER")
        if s["warnings"]:
            flags.extend(s["warnings"])
        flag_str = "; ".join(flags) if flags else "ok"
        print(
            f"{s['subject_id']:<12} "
            f"{s['n_win_ec']:>4}/{s['n_win_eo']:<5} "
            f"{s['ec_sec']:>5.1f}/{s['eo_sec']:<6.1f} "
            f"{s['ica_excluded']:>4d} "
            f"{qc['rms']:>10.2e} "
            f"{qc['p99_abs']:>10.2e} "
            f"{qc['scale_ratio_vs_median']:>7.2f} "
            f"{qc['frac_negative'] * 100:>5.1f}%  {flag_str}"
        )

    print(f"\n=== Сводка парного сравнения ЗГ vs ОГ (68 ROI × 7 диапазонов = 476 тестов) ===")
    print(
        f"{'Диапазон':<22} {'t FDR<0.05':>12} {'t globFDR':>11} "
        f"{'W FDR<0.05':>12} {'W globFDR':>11} {'t p<0.05':>9} {'max t':>8}"
    )
    print("-" * 92)
    for bid, b in res["bands"].items():
        max_t = max(r["t_stat"] for r in b["rois"])
        print(
            f"{b['label_ru']:<22} "
            f"{b['n_sig_ttest_fdr']:>9d}/68 "
            f"{b['n_sig_ttest_global_fdr']:>8d}/68 "
            f"{b['n_sig_wilcoxon_fdr']:>9d}/68 "
            f"{b['n_sig_wilcoxon_global_fdr']:>8d}/68 "
            f"{b['n_sig_ttest_uncorr']:>6d}/68 "
            f"{max_t:>+8.2f}"
        )

    alpha = res["bands"]["alpha"]
    top_rows = sorted(alpha["rois"], key=lambda r: r["t_stat"], reverse=True)[: args.top]
    print(f"\n=== Топ-{args.top} зон: {alpha['label_ru']} (ЗГ > ОГ, N={n_subj}) ===")
    print(
        f"{'Зона (атлас Д–К)':<45} {'t':>7} {'q_t':>8} {'p_W':>8} {'q_W':>8} "
        f"{'dz':>6} {'Δ%':>7} {'EC>EO':>6}"
    )
    print("-" * 105)
    for r in top_rows:
        print(
            f"{r['loc_name'][:44]:<45} "
            f"{r['t_stat']:>+7.2f} "
            f"{r['q_ttest']:>8.4g} "
            f"{r['p_wilcoxon']:>8.4g} "
            f"{r['q_wilcoxon']:>8.4g} "
            f"{r['cohens_dz']:>+6.2f} "
            f"{r['suppression_pct']:>+6.1f}% "
            f"{r['n_ec_gt_eo']:>2d}/{n_subj:<3d}"
        )

    out_dir = PROJECT_ROOT / "data" / "processed" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_cap{int(args.max_block_sec)}s" if args.max_block_sec else ""
    json_path = out_dir / f"group_ec_eo_{args.cond}{suffix}.json"
    csv_path = out_dir / f"group_ec_eo_{args.cond}{suffix}_all_bands.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "band_id", "band_label", "roi_idx", "raw_name", "loc_name",
        "mean_ec_db", "mean_eo_db", "diff_db", "suppression_pct", "cohens_dz",
        "n_ec_gt_eo", "t_stat", "p_ttest", "q_ttest", "q_ttest_global",
        "w_stat", "p_wilcoxon", "q_wilcoxon", "q_wilcoxon_global",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for bid, b in res["bands"].items():
            for r in b["rois"]:
                writer.writerow({"band_id": bid, "band_label": b["label_ru"], **r})

    print(f"\nСохранено:\n  JSON: {json_path}\n  CSV:  {csv_path}")


if __name__ == "__main__":
    main()