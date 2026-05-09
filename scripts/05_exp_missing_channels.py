import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.krsrl.data import (
    load_npz,
    get_split_arrays,
    to_tensor,
    get_device,
    apply_missing_channels,
    sample_missing_channels,
)
from src.krsrl.model import build_encoder_from_config
from src.krsrl.train import load_checkpoint, evaluate
from src.krsrl.utils import load_config, ensure_dir, save_json


def write_raw_csv(path: Path, rows: list[dict]) -> None:
    ensure_dir(path.parent)

    fieldnames = [
        "n_missing",
        "run",
        "missing_channels",
        "test_r2",
        "test_rmse",
        "test_cc",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["missing_channels"] = " ".join(map(str, row["missing_channels"]))
            writer.writerow(row)


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    ensure_dir(path.parent)

    fieldnames = [
        "n_missing",
        "r2_mean",
        "r2_std",
        "rmse_mean",
        "rmse_std",
        "cc_mean",
        "cc_std",
        "num_runs",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    n_values = sorted(set(r["n_missing"] for r in rows))

    for n in n_values:
        sub = [r for r in rows if r["n_missing"] == n]

        r2 = np.array([r["test_r2"] for r in sub], dtype=np.float64)
        rmse = np.array([r["test_rmse"] for r in sub], dtype=np.float64)
        cc = np.array([r["test_cc"] for r in sub], dtype=np.float64)

        out.append({
            "n_missing": int(n),
            "r2_mean": float(r2.mean()),
            "r2_std": float(r2.std(ddof=0)),
            "rmse_mean": float(rmse.mean()),
            "rmse_std": float(rmse.std(ddof=0)),
            "cc_mean": float(cc.mean()),
            "cc_std": float(cc.std(ddof=0)),
            "num_runs": int(len(sub)),
        })

    return out


def plot_missing(summary_rows: list[dict], save_path: Path) -> None:
    ensure_dir(save_path.parent)

    n_missing = np.array([r["n_missing"] for r in summary_rows])
    r2_mean = np.array([r["r2_mean"] for r in summary_rows])
    r2_std = np.array([r["r2_std"] for r in summary_rows])
    cc_mean = np.array([r["cc_mean"] for r in summary_rows])
    cc_std = np.array([r["cc_std"] for r in summary_rows])

    plt.figure(figsize=(7, 5))
    plt.errorbar(n_missing, r2_mean, yerr=r2_std, marker="o", capsize=4, label="Test R2")
    plt.errorbar(n_missing, cc_mean, yerr=cc_std, marker="o", capsize=4, label="Test CC")
    plt.xlabel("Number of missing channels")
    plt.ylabel("Score")
    plt.title("Missing-channel robustness")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/krsrl_best.pt")
    parser.add_argument("--missing", nargs="+", type=int, default=[0, 5, 10, 15, 20, 25])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = load_config(ROOT / args.config)

    seed = int(args.seed if args.seed is not None else cfg["train"].get("seed", 42))

    processed_npz = ROOT / cfg["data"]["processed_npz"]
    ckpt_path = ROOT / args.checkpoint

    output_dir = ROOT / cfg["output"].get("save_dir", "outputs")
    result_dir = output_dir / "results"
    figure_dir = output_dir / "figures"

    ensure_dir(result_dir)
    ensure_dir(figure_dir)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[INFO] Loading processed data: {processed_npz}")
    data = load_npz(processed_npz)

    X_train, y_train = get_split_arrays(data, "train")
    X_test, y_test = get_split_arrays(data, "test")

    print(f"[INFO] X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[INFO] X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    device = get_device(cfg["train"].get("device", "cuda"))
    print(f"[INFO] Device: {device}")

    encoder = build_encoder_from_config(cfg).to(device)

    ckpt = load_checkpoint(
        path=ckpt_path,
        encoder=encoder,
        optimizer=None,
        map_location=device,
    )

    proto_idx = ckpt["prototype_indices"].astype(np.int64)

    X_proto_full = X_train[proto_idx]
    y_proto_np = y_train[proto_idx]

    print(f"[INFO] Loaded checkpoint: {ckpt_path}")
    print(f"[INFO] Best epoch: {ckpt['epoch']}")
    print(f"[INFO] Best val R2 in checkpoint: {ckpt['best_val_r2']:.4f}")
    print(f"[INFO] Prototypes: {len(proto_idx)}")

    sigma = float(cfg["model"].get("sigma", 1.0))
    n_channels = X_train.shape[1]

    y_proto = to_tensor(y_proto_np, device=device)
    y_test_t = to_tensor(y_test, device=device)

    raw_rows = []

    total_jobs = sum(1 if n == 0 else args.runs for n in args.missing)

    with tqdm(total=total_jobs, desc="Missing-channel eval") as pbar:
        for n_missing in args.missing:
            n_runs = 1 if n_missing == 0 else args.runs

            for run in range(n_runs):
                run_seed = seed + 1000 * n_missing + run

                missing_channels = sample_missing_channels(
                    n_channels=n_channels,
                    n_missing=n_missing,
                    seed=run_seed,
                )

                X_proto_drop = apply_missing_channels(X_proto_full, missing_channels)
                X_test_drop = apply_missing_channels(X_test, missing_channels)

                X_proto = to_tensor(X_proto_drop, device=device)
                X_test_t = to_tensor(X_test_drop, device=device)

                metrics, _ = evaluate(
                    encoder=encoder,
                    X_eval=X_test_t,
                    y_eval=y_test_t,
                    X_proto=X_proto,
                    y_proto=y_proto,
                    sigma=sigma,
                    chunk_size=1024,
                )

                row = {
                    "n_missing": int(n_missing),
                    "run": int(run),
                    "missing_channels": missing_channels.astype(int).tolist(),
                    "test_r2": float(metrics["r2"]),
                    "test_rmse": float(metrics["rmse"]),
                    "test_cc": float(metrics["cc"]),
                }
                raw_rows.append(row)

                print(
                    f"[RESULT] missing={n_missing:02d} | run={run} | "
                    f"test_r2={row['test_r2']:.4f} | "
                    f"test_rmse={row['test_rmse']:.4f} | "
                    f"test_cc={row['test_cc']:.4f}"
                )

                pbar.update(1)

    summary_rows = summarize(raw_rows)

    raw_csv = result_dir / "missing_channel_results_raw.csv"
    summary_csv = result_dir / "missing_channel_results_summary.csv"
    json_path = result_dir / "missing_channel_results.json"
    fig_path = figure_dir / "missing_channel_r2_cc.png"

    write_raw_csv(raw_csv, raw_rows)
    write_summary_csv(summary_csv, summary_rows)

    save_json(
        {
            "checkpoint": str(ckpt_path),
            "missing_values": args.missing,
            "runs": int(args.runs),
            "raw": raw_rows,
            "summary": summary_rows,
        },
        json_path,
    )

    plot_missing(summary_rows, fig_path)

    print("[OK] Missing-channel experiment complete")
    print(f"[OK] Raw CSV:     {raw_csv}")
    print(f"[OK] Summary CSV: {summary_csv}")
    print(f"[OK] JSON:        {json_path}")
    print(f"[OK] FIG:         {fig_path}")

    print("\n========== Summary ==========")
    for row in summary_rows:
        print(
            f"missing={row['n_missing']:02d} | "
            f"R2={row['r2_mean']:.4f}±{row['r2_std']:.4f} | "
            f"RMSE={row['rmse_mean']:.4f}±{row['rmse_std']:.4f} | "
            f"CC={row['cc_mean']:.4f}±{row['cc_std']:.4f}"
        )


if __name__ == "__main__":
    main()
