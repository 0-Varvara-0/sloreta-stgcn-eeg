from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.connectivity.static_graphs import (  # noqa: E402
    MEASURE_LABELS_RU,
    _safe_float,
    run_phase3a_pipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Этап 3a: статические графы связности (dwPLI и |imCoh|) на блоках EC/EO по 7 диапазонам."
    )
    parser.add_argument("--manifest", default="data/processed/manifest.json")
    parser.add_argument("--conditions", nargs="+", default=["fon", "other", "own"])
    parser.add_argument("--win-sec", type=float, default=4.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--boundary-pad-sec", type=float, default=0.5)
    parser.add_argument("--max-block-sec", type=float, default=None)
    parser.add_argument("--density", type=float, default=0.20)
    parser.add_argument("--out-dir", default="results/phase3a")
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(
        f"Запуск Этапа 3a | win={args.win_sec:.1f}s, overlap={args.overlap:.2f}, "
        f"boundary_pad={args.boundary_pad_sec:.2f}s, density={args.density:.2f}"
    )
    res = run_phase3a_pipeline(
        manifest_path=ROOT / args.manifest,
        conditions=tuple(args.conditions),
        win_sec=args.win_sec,
        overlap=args.overlap,
        boundary_pad_sec=args.boundary_pad_sec,
        max_block_sec=args.max_block_sec,
        density=args.density,
        lang="ru",
        verbose=True,
    )
    elapsed = time.perf_counter() - t0

    bundle = res["bundle"]
    win_qc = bundle["win_qc_df"]
    edge_ec_eo = res["edge_ec_eo"]
    global_lmm = res["global_lmm"]
    node_sum = res["node_summary"]
    node_roi = res["node_roi"]
    edge_sum = res["edge_screen_summary"]
    edge_top = res["edge_lmm_top"]

    print(
        f"\n=== Этап 3a выполнен за {elapsed:.1f}с | N={len(bundle['subjects'])} | "
        f"Условия: {', '.join(bundle['conditions'])} | 7 диапазонов × 68 ROI ==="
    )
    print(
        f"Окна EC: min={int(win_qc['n_win_ec'].min())}, med={win_qc['n_win_ec'].median():.0f}, "
        f"max={int(win_qc['n_win_ec'].max())}, drop_boundary={int(win_qc['n_dropped_ec'].sum())}"
    )
    print(
        f"Окна EO: min={int(win_qc['n_win_eo'].min())}, med={win_qc['n_win_eo'].median():.0f}, "
        f"max={int(win_qc['n_win_eo'].max())}, drop_boundary={int(win_qc['n_dropped_eo'].sum())}"
    )

    print("\n=== 1. Позитивный контроль связности: EC vs EO (2278 рёбер, BH FDR) ===")
    for measure in bundle["measures"]:
        print(f"\n-- {MEASURE_LABELS_RU[measure]} --")
        print(f"{'Условие':<8} {'Диапазон':<20} {'EC':>7} {'EO':>7} {'Δ':>8} {'FDR<0.05':>10} {'p<0.05':>9} {'Top edge / t'}")
        print("-" * 108)
        sub = edge_ec_eo[edge_ec_eo["measure"] == measure]
        for _, r in sub.iterrows():
            print(
                f"{r['condition']:<8} {r['band_label']:<20} "
                f"{r['mean_ec']:>7.4f} {r['mean_eo']:>7.4f} {r['mean_diff']:>+8.4f} "
                f"{int(r['n_fdr']):>5d}/2278 {int(r['n_p05']):>4d}/2278 "
                f"{r['top_edge']} (t={r['top_t']:+.2f}, {int(r['top_agree'])}/{len(bundle['subjects'])})"
            )

    print("\n=== 2. Глобальные графовые метрики: LMM fon/other/own (raw vs clean, FDR по 7 диапазонам) ===")
    print(f"{'Мера':<6} {'Метрика':<18} {'Сост':<6} {'Диапазон':<8} {'rawF':>6} {'rawq':>6} {'clnF':>6} {'clnq':>6} {'ICC':>5} {'LOSO_p':>7}")
    print("-" * 82)
    shown_glob = global_lmm[(global_lmm["raw_p"] < 0.05) | (global_lmm["clean_p"] < 0.05)].copy()
    if shown_glob.empty:
        print("(Нет глобальных метрик с raw p < 0.05 или clean p < 0.05 — см. lmm_global_summary.csv)")
    else:
        for _, r in shown_glob.sort_values(["clean_q", "clean_p"]).head(40).iterrows():
            lp = f"{r['clean_loso_max_p']:.4f}" if np.isfinite(r["clean_loso_max_p"]) else "—"
            print(
                f"{r['measure']:<6} {r['metric_id']:<18} {r['state']:<6} {r['band_id']:<8} "
                f"{r['raw_f']:>6.2f} {r['raw_q']:>6.3f} {r['clean_f']:>6.2f} {r['clean_q']:>6.3f} "
                f"{r['mean_icc']:>5.2f} {lp:>7}"
            )

    print("\n=== 3. Узловая сила (node_strength, 68 ROI): LMM fon/other/own ===")
    print(f"{'Мера':<6} {'Диапазон':<8} {'Сост':<6} {'rawFDR':>7} {'clnFDR':>7} {'raw p<.05':>10} {'cln p<.05':>10} {'ICC':>5} {'maxF':>6}  Top ROI")
    print("-" * 98)
    for _, r in node_sum.iterrows():
        print(
            f"{r['measure']:<6} {r['band_id']:<8} {r['state']:<6} "
            f"{int(r['raw_n_fdr']):>4d}/68 {int(r['clean_n_fdr']):>4d}/68 "
            f"{int(r['raw_n_p05']):>7d}/68 {int(r['clean_n_p05']):>7d}/68 "
            f"{r['mean_icc']:>5.2f} {r['clean_max_f']:>6.2f}  {r['clean_top_roi_raw']}"
        )

    print("\n=== 4. Скрининг рёбер (2278 рёбер): RM-ANOVA fon/other/own + проверка clean LMM ===")
    print(f"{'Мера':<6} {'Диапазон':<8} {'Сост':<6} {'rawFDR':>10} {'raw p<.05':>10} {'maxF':>6} {'chk':>4} {'cln<.01':>8} {'maxF_cln':>8}  Top edge")
    print("-" * 108)
    for _, r in edge_sum.iterrows():
        mc = f"{r['checked_max_clean_f']:.2f}" if np.isfinite(r["checked_max_clean_f"]) else "—"
        print(
            f"{r['measure']:<6} {r['band_id']:<8} {r['state']:<6} "
            f"{int(r['raw_n_fdr']):>5d}/2278 {int(r['raw_n_p05']):>5d}/2278 "
            f"{r['raw_max_f']:>6.2f} {int(r['n_checked_clean']):>4d} {int(r['n_checked_clean_p01']):>8d} "
            f"{mc:>8}  {r['raw_top_edge']}"
        )

    np.savez_compressed(
        out_dir / "phase3a_arrays.npz",
        subjects=np.asarray(bundle["subjects"]),
        conditions=np.asarray(bundle["conditions"]),
        roi_names=np.asarray(bundle["roi_names"]),
        band_ids=np.asarray(bundle["band_ids"]),
        measures=np.asarray(bundle["measures"]),
        global_metric_ids=np.asarray(bundle["global_metric_ids"]),
        triu_i=bundle["triu_i"],
        triu_j=bundle["triu_j"],
        dwpli_ec=bundle["dwpli_ec"],
        dwpli_eo=bundle["dwpli_eo"],
        imcoh_ec=bundle["imcoh_ec"],
        imcoh_eo=bundle["imcoh_eo"],
        global_ec=bundle["global_ec"],
        global_eo=bundle["global_eo"],
        strength_ec=bundle["strength_ec"],
        strength_eo=bundle["strength_eo"],
        n_win_ec=bundle["n_win_ec"],
        n_win_eo=bundle["n_win_eo"],
        n_dropped_ec=bundle["n_dropped_ec"],
        n_dropped_eo=bundle["n_dropped_eo"],
        win_sec=np.float64(bundle["win_sec"]),
        overlap=np.float64(bundle["overlap"]),
        boundary_pad_sec=np.float64(bundle["boundary_pad_sec"]),
        density=np.float64(bundle["density"]),
    )

    win_qc.to_csv(out_dir / "window_qc.csv", index=False)
    edge_ec_eo.to_csv(out_dir / "edge_ec_eo_summary.csv", index=False)
    global_lmm.to_csv(out_dir / "lmm_global_summary.csv", index=False)
    node_sum.to_csv(out_dir / "lmm_node_strength_summary.csv", index=False)
    node_roi.to_csv(out_dir / "lmm_node_strength_roi.csv", index=False)
    edge_sum.to_csv(out_dir / "edge_cond_screen_summary.csv", index=False)
    edge_top.to_csv(out_dir / "edge_lmm_top.csv", index=False)

    summary_json = {
        "params": {
            "win_sec": bundle["win_sec"],
            "overlap": bundle["overlap"],
            "boundary_pad_sec": bundle["boundary_pad_sec"],
            "max_block_sec": args.max_block_sec,
            "density": bundle["density"],
            "conditions": bundle["conditions"],
            "n_subjects": len(bundle["subjects"]),
            "elapsed_sec": round(elapsed, 2),
        },
        "window_qc_totals": {
            "ec_min": int(win_qc["n_win_ec"].min()),
            "ec_median": _safe_float(win_qc["n_win_ec"].median()),
            "ec_max": int(win_qc["n_win_ec"].max()),
            "ec_dropped_boundary": int(win_qc["n_dropped_ec"].sum()),
            "eo_min": int(win_qc["n_win_eo"].min()),
            "eo_median": _safe_float(win_qc["n_win_eo"].median()),
            "eo_max": int(win_qc["n_win_eo"].max()),
            "eo_dropped_boundary": int(win_qc["n_dropped_eo"].sum()),
        },
        "totals": {
            "global_raw_fdr": int((global_lmm["raw_q"] < 0.05).sum()),
            "global_clean_fdr": int((global_lmm["clean_q"] < 0.05).sum()),
            "node_raw_fdr": int(node_sum["raw_n_fdr"].sum()),
            "node_clean_fdr": int(node_sum["clean_n_fdr"].sum()),
            "edge_screen_raw_fdr": int(edge_sum["raw_n_fdr"].sum()),
        },
    }
    with open(out_dir / "phase3a_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print(f"\nСохранено в: {out_dir}")


if __name__ == "__main__":
    main()