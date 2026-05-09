import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.krsrl.data import (
    load_npz,
    get_split_arrays,
    build_loader,
    to_tensor,
    get_device,
    subset_by_first_minutes,
)
from src.krsrl.kernel import select_prototypes_by_velocity
from src.krsrl.model import build_encoder_from_config
from src.krsrl.train import train_one_epoch, evaluate, save_checkpoint
from src.krsrl.utils import load_config, ensure_dir, set_seed, save_json


def write_csv(path: Path, rows: list[dict]) -> None:
    ensure_dir(path.parent)

    fieldnames = [
        "minutes",
        "n_train",
        "best_epoch",
        "best_val_r2",
        "test_r2",
        "test_rmse",
        "test_cc",
        "num_prototypes",
        "epochs",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_small_data(results: list[dict], save_path: Path) -> None:
    ensure_dir(save_path.parent)

    minutes = [r["minutes"] for r in results]
    r2 = [r["test_r2"] for r in results]
    cc = [r["test_cc"] for r in results]

    plt.figure(figsize=(7, 5))
    plt.plot(minutes, r2, marker="o", label="Test R2")
    plt.plot(minutes, cc, marker="o", label="Test CC")
    plt.xlabel("Training data length (minutes)")
    plt.ylabel("Score")
    plt.title("Small-data robustness")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def run_one_setting(
    cfg: dict,
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    minutes: float,
    epochs: int,
    device: torch.device,
    seed: int,
    save_ckpt: bool,
) -> dict:
    bin_ms = int(cfg["data"].get("bin_ms", 100))

    X_train, y_train = subset_by_first_minutes(
        X_train_full,
        y_train_full,
        minutes=minutes,
        bin_ms=bin_ms,
    )

    n_train = len(X_train)

    if n_train < 8:
        raise ValueError(f"Too few training samples for {minutes} min: {n_train}")

    batch_size = int(cfg["train"].get("batch_size", 128))
    lr = float(cfg["train"].get("lr", 0.001))
    weight_decay = float(cfg["train"].get("weight_decay", 0.0001))

    sigma = float(cfg["model"].get("sigma", 1.0))
    lambda_k2n = float(cfg["model"].get("lambda_k2n", 100.0))
    neural_sigma = float(cfg["model"].get("neural_sigma", 1.0))
    velocity_sigma = float(cfg["model"].get("velocity_sigma", 1.0))

    requested_prototypes = int(cfg["model"].get("num_prototypes", 300))
    num_prototypes = min(requested_prototypes, n_train)

    proto_idx = select_prototypes_by_velocity(
        y_train=y_train,
        num_prototypes=num_prototypes,
        seed=seed,
    )

    X_proto_np = X_train[proto_idx]
    y_proto_np = y_train[proto_idx]

    train_loader = build_loader(
        X=X_train,
        y=y_train,
        batch_size=min(batch_size, n_train),
        shuffle=True,
        num_workers=0,
    )

    X_proto = to_tensor(X_proto_np, device=device)
    y_proto = to_tensor(y_proto_np, device=device)

    X_val_t = to_tensor(X_val, device=device)
    y_val_t = to_tensor(y_val, device=device)

    X_test_t = to_tensor(X_test, device=device)
    y_test_t = to_tensor(y_test, device=device)

    encoder = build_encoder_from_config(cfg).to(device)
    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val_r2 = -1e9
    best_epoch = -1
    best_state = None

    desc = f"small-data {minutes:g} min"
    for epoch in tqdm(range(1, epochs + 1), desc=desc, leave=False):
        train_one_epoch(
            encoder=encoder,
            loader=train_loader,
            optimizer=optimizer,
            X_proto=X_proto,
            y_proto=y_proto,
            sigma=sigma,
            lambda_k2n=lambda_k2n,
            device=device,
            neural_sigma=neural_sigma,
            velocity_sigma=velocity_sigma,
        )

        val_metrics, _ = evaluate(
            encoder=encoder,
            X_eval=X_val_t,
            y_eval=y_val_t,
            X_proto=X_proto,
            y_proto=y_proto,
            sigma=sigma,
            chunk_size=1024,
        )

        if val_metrics["r2"] > best_val_r2:
            best_val_r2 = val_metrics["r2"]
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in encoder.state_dict().items()
            }

    if best_state is not None:
        encoder.load_state_dict(best_state)

    test_metrics, _ = evaluate(
        encoder=encoder,
        X_eval=X_test_t,
        y_eval=y_test_t,
        X_proto=X_proto,
        y_proto=y_proto,
        sigma=sigma,
        chunk_size=1024,
    )

    if save_ckpt:
        ckpt_dir = ROOT / cfg["output"].get("save_dir", "outputs") / "checkpoints" / "small_data"
        ckpt_path = ckpt_dir / f"krsrl_small_{minutes:g}min.pt"
        save_checkpoint(
            path=ckpt_path,
            encoder=encoder,
            optimizer=optimizer,
            epoch=best_epoch,
            best_val_r2=best_val_r2,
            cfg=cfg,
            prototype_indices=proto_idx,
        )

    return {
        "minutes": float(minutes),
        "n_train": int(n_train),
        "best_epoch": int(best_epoch),
        "best_val_r2": float(best_val_r2),
        "test_r2": float(test_metrics["r2"]),
        "test_rmse": float(test_metrics["rmse"]),
        "test_cc": float(test_metrics["cc"]),
        "num_prototypes": int(len(proto_idx)),
        "epochs": int(epochs),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--minutes", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-ckpt", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = load_config(ROOT / args.config)

    seed = int(args.seed if args.seed is not None else cfg["train"].get("seed", 42))
    set_seed(seed)

    epochs = int(args.epochs if args.epochs is not None else cfg["train"].get("epochs", 100))

    processed_npz = ROOT / cfg["data"]["processed_npz"]
    output_dir = ROOT / cfg["output"].get("save_dir", "outputs")
    result_dir = output_dir / "results"
    figure_dir = output_dir / "figures"

    ensure_dir(result_dir)
    ensure_dir(figure_dir)

    print(f"[INFO] Loading processed data: {processed_npz}")
    data = load_npz(processed_npz)

    X_train_full, y_train_full = get_split_arrays(data, "train")
    X_val, y_val = get_split_arrays(data, "val")
    X_test, y_test = get_split_arrays(data, "test")

    print(f"[INFO] X_train_full: {X_train_full.shape}, y_train_full: {y_train_full.shape}")
    print(f"[INFO] X_val:        {X_val.shape}, y_val:        {y_val.shape}")
    print(f"[INFO] X_test:       {X_test.shape}, y_test:       {y_test.shape}")

    device = get_device(cfg["train"].get("device", "cuda"))
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Epochs per setting: {epochs}")
    print(f"[INFO] Minutes: {args.minutes}")

    results = []

    for minutes in args.minutes:
        row = run_one_setting(
            cfg=cfg,
            X_train_full=X_train_full,
            y_train_full=y_train_full,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            minutes=minutes,
            epochs=epochs,
            device=device,
            seed=seed,
            save_ckpt=args.save_ckpt,
        )
        results.append(row)

        print(
            f"[RESULT] {minutes:g} min | "
            f"n_train={row['n_train']} | "
            f"best_val_r2={row['best_val_r2']:.4f}@{row['best_epoch']} | "
            f"test_r2={row['test_r2']:.4f} | "
            f"test_rmse={row['test_rmse']:.4f} | "
            f"test_cc={row['test_cc']:.4f}"
        )

    csv_path = result_dir / "small_data_results.csv"
    json_path = result_dir / "small_data_results.json"
    fig_path = figure_dir / "small_data_r2_cc.png"

    write_csv(csv_path, results)
    save_json({"results": results}, json_path)
    plot_small_data(results, fig_path)

    print("[OK] Small-data experiment complete")
    print(f"[OK] CSV:  {csv_path}")
    print(f"[OK] JSON: {json_path}")
    print(f"[OK] FIG:  {fig_path}")


if __name__ == "__main__":
    main()
