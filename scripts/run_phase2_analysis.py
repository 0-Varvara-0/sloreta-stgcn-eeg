from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.cross_condition import run_phase2_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Этап 2: очистка от ковариат, нелинейная динамика Россо, LMM fon/other/own и сравнение людей."
    )
    parser.add_argument(
        "--manifest",
        default="data/processed/manifest.json",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["fon", "other", "own"],
    )
    parser.add_argument(
        "--deconfound-method",
        choices=["none", "within_1stage"],
        default="within_1stage",
    )
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--covariates-csv", default=None)
    parser.add_argument("--win-sec-psd", type=float, default=2.0)
    parser.add_argument("--win-sec-nl", type=float, default=4.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--max-block-sec", type=float, default=None)
    parser.add_argument("--morlet-norm", choices=["octave", "l2"], default="octave")
    parser.add_argument(
        "--hws-cluster-metric",
        choices=["h_ws_dyadic", "h_ws_morlet"],
        default="h_ws_dyadic",
    )
    parser.add_argument(
        "--out-dir",
        default="results/phase2",
    )
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    res = run_phase2_pipeline(
        manifest_path=ROOT / args.manifest,
        conditions=tuple(args.conditions),
        deconfound_method=args.deconfound_method,
        ridge_alpha=args.ridge_alpha,
        covariates_csv=args.covariates_csv,
        win_sec_psd=args.win_sec_psd,
        win_sec_nl=args.win_sec_nl,
        overlap=args.overlap,
        max_block_sec=args.max_block_sec,
        lang="ru",
        morlet_scale_norm=args.morlet_norm,
        hws_cluster_metric=args.hws_cluster_metric,
    )

    bundle = res["bundle"]
    intersubj = res["intersubj"]

    print(
        f"\n=== Этап 2 выполнен | N = {len(bundle['subjects'])} | "
        f"Условия: {', '.join(bundle['conditions'])} | "
        f"Очистка: {args.deconfound_method} | "
        f"morlet={args.morlet_norm} | hws={args.hws_cluster_metric} ==="
    )

    print("\n=== 1. Нелинейная динамика Россо: ЗГ vs ОГ внутри каждого условия (68 ROI) ===")
    print(f"{'Условие':<8} {'Метрика':<36} {'EC':>7} {'EO':>7} {'Δ':>8} {'FDR<0.05':>9} {'Top ROI / t':<30}")
    print("-" * 112)
    for row in res["nl_ec_eo"]:
        print(
            f"{row['condition']:<8} {row['metric_label']:<36} "
            f"{row['mean_ec']:>7.3f} {row['mean_eo']:>7.3f} {row['mean_diff_ec_minus_eo']:>+8.4f} "
            f"{row['n_sig_fdr']:>4d}/68  {row['top_roi_raw']} (t={row['top_t']:+.2f}, {row['n_agree_top']}/{len(bundle['subjects'])})"
        )

    print("\n=== 2. Смешанная модель LMM: fon vs other vs own (до vs после очистки от ковариат) ===")
    df_sum = pd.DataFrame(res["lmm_summary"])
    show_ids = {"power_theta", "power_alpha", "power_beta2", "h_ws_morlet", "h_ws_dyadic", "h_pe", "c_mpr"}
    df_show = df_sum[df_sum["metric_id"].isin(show_ids)].copy()
    print(f"{'Метрика':<34} {'Сост':<6} {'raw FDR':>8} {'proc FDR':>8} {'cln FDR':>8} {'raw p<0.05':>10} {'cln p<0.05':>10} {'ICC':>5} {'s2_rat':>6} {'maxF(cln)':>9}")
    print("-" * 113)
    for _, r in df_show.iterrows():
        print(
            f"{r['metric_label'][:33]:<34} {r['state']:<6} "
            f"{int(r['raw_n_fdr']):>5d}/68 {int(r['proc_n_fdr']):>5d}/68 {int(r['clean_n_fdr']):>5d}/68 "
            f"{int(r['raw_n_p05']):>7d}/68 {int(r['clean_n_p05']):>7d}/68 "
            f"{r['mean_icc']:>5.2f} {r['mean_sigma2_ratio']:>6.2f} {r['clean_max_f']:>9.2f}"
        )

    print("\n=== 3. Сравнение между людьми (PCA, кластеры Ward, сходство, реактивность) ===")
    evr = ", ".join(f"PC{i+1}={v*100:.1f}%" for i, v in enumerate(intersubj["pca_explained_ratio"]))
    print(f"Объяснённая дисперсия PCA: {evr}")
    print(f"{'Subject':<13} {'αΔ dB':>7} {'α↓%':>7} {'H_WS EC→EO':>13} {'H_PE EC→EO':>13} {'r_topo':>7} {'dist_z':>7} {'k2':>3} {'k3':>3}")
    print("-" * 86)
    for sr in intersubj["subject_rows"]:
        print(
            f"{sr['subject_id']:<13} {sr['alpha_post_diff_db']:>+7.2f} {sr['alpha_post_supp_pct']:>6.1f}% "
            f"{sr['hws_post_ec']:.3f}→{sr['hws_post_eo']:.3f}  "
            f"{sr['hpe_post_ec']:.3f}→{sr['hpe_post_eo']:.3f}  "
            f"{sr['mean_topo_corr']:>7.3f} {sr['dist_z']:>+7.2f} {sr['cluster_k2']:>3d} {sr['cluster_k3']:>3d}"
        )

    # Сохраняем таблицы, сводку и массивы для графиков, связности/ML и GUI
    pd.DataFrame(res["nl_ec_eo"]).to_csv(out_dir / "nonlinear_ec_eo.csv", index=False)
    df_sum.to_csv(out_dir / "lmm_summary.csv", index=False)
    pd.DataFrame(res["lmm_roi_raw"]).to_csv(out_dir / "lmm_roi_raw.csv", index=False)
    pd.DataFrame(res["lmm_roi_proc"]).to_csv(out_dir / "lmm_roi_proc.csv", index=False)
    pd.DataFrame(res["lmm_roi_clean"]).to_csv(out_dir / "lmm_roi_deconfounded.csv", index=False)
    pd.DataFrame(intersubj["subject_rows"]).to_csv(out_dir / "intersubject_profiles.csv", index=False)
    pd.DataFrame(intersubj["icc_rows"]).to_csv(out_dir / "icc_by_roi.csv", index=False)
    bundle["obs_df"].drop(columns=["preprocess", "qc"], errors="ignore").to_csv(
        out_dir / "technical_covariates.csv", index=False
    )

    np.savez_compressed(
        out_dir / "phase2_arrays.npz",
        subjects=np.asarray(bundle["subjects"]),
        conditions=np.asarray(bundle["conditions"]),
        roi_names=np.asarray(bundle["roi_names"]),
        power_ec=bundle["power_ec"],
        power_eo=bundle["power_eo"],
        nl_ec=bundle["nl_ec"],
        nl_eo=bundle["nl_eo"],
        pca_scores=intersubj["pca_scores"],
        pca_explained_ratio=np.asarray(intersubj["pca_explained_ratio"]),
        dist_euclidean=intersubj["dist_euclidean"],
        corr_topography=intersubj["corr_topography"],
        linkage_ward=intersubj["linkage_ward"],
        cluster_k2=intersubj["cluster_k2"],
        cluster_k3=intersubj["cluster_k3"],
    )

    summary_json = {
        "params": res["params"],
        "subjects": bundle["subjects"],
        "conditions": bundle["conditions"],
        "roi_names": bundle["roi_names"],
        "pca_explained_ratio": intersubj["pca_explained_ratio"],
        "covariate_balance": res["covariate_balance"],
        "nl_ec_eo": res["nl_ec_eo"],
        "lmm_summary": res["lmm_summary"],
        "intersubject_profiles": intersubj["subject_rows"],
    }
    with open(out_dir / "phase2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print(f"\nСохранено в: {out_dir}")


if __name__ == "__main__":
    main()