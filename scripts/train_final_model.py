from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.trainer import ALL_NL_FEATURES, BAND_SETS, train_brainnet_ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение ансамбля MiniBrainNetCNN (v3)")
    parser.add_argument("--data", type=Path, default=Path("results/phase3b/dynamic_dwpli.npz"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/brainnet_eo_core5.pt"))
    parser.add_argument("--state", type=str, default="EO", choices=["EC", "EO"])
    parser.add_argument("--bands", type=str, default="core5", choices=list(BAND_SETS.keys()))
    parser.add_argument("--no-psd", action="store_true", help="Отключить log-PSD в узловой ветке")
    parser.add_argument(
        "--nl-features",
        type=str,
        default="",
        help=f"Нелинейные признаки через запятую (из {','.join(ALL_NL_FEATURES)})",
    )
    parser.add_argument("--c-e2e", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--holdout-subject", type=str, default="")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    nl_list = [x.strip() for x in args.nl_features.split(",") if x.strip()]

    info = train_brainnet_ensemble(
        data_path=args.data,
        out_path=args.out,
        state=args.state,
        bands=args.bands,
        use_psd_feat=not args.no_psd,
        nl_features=nl_list,
        c_e2e=args.c_e2e,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        noise_std=args.noise_std,
        seeds=seeds,
        holdout_subject=args.holdout_subject,
    )
    nl_txt = ",".join(info["nl_features"]) if info["nl_features"] else "нет"
    print(
        f"Сохранено: {info['out_path']} ({info['size_kb']:.1f} КБ, v3) | "
        f"субъектов: {info['n_subjects']} | PSD={'да' if info['use_psd_feat'] else 'нет'} | "
        f"нелин.: {nl_txt} | in-sample acc={info['in_sample_train_acc']:.3f} | {info['elapsed_sec']:.1f}с"
    )


if __name__ == "__main__":
    main()