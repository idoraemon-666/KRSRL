import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.krsrl.data import (
    load_npz,
    get_split_arrays,
    to_tensor,
    get_device,
)
from src.krsrl.model import build_encoder_from_config
from src.krsrl.train import load_checkpoint, evaluate
from src.krsrl.utils import load_config, ensure_dir, save_json


def plot_velocity_trace(y_true, y_pred, save_path: Path, max_points: int = 500):
    ensure_dir(save_path.parent)

    n = min(max_points, len(y_true))
    t = np.arange(n)

    plt.figure(figsize=(12, 5))
    plt.plot(t, y_true[:n, 0], label="true vx")
    plt.plot(t, y_pred[:n, 0], label="pred vx", linestyle="--")
    plt.plot(t, y_true[:n, 1], label="true vy")
    plt.plot(t, y_pred[:n, 1], label="pred vy", linestyle="--")
    plt.xlabel("sample")
    plt.ylabel("velocity")
    plt.title("Predicted vs True Velocity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_scatter(y_true, y_pred, save_path: Path):
    ensure_dir(save_path.parent)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true[:, 0], y_pred[:, 0], s=5, alpha=0.5, label="vx")
    plt.scatter(y_true[:, 1], y_pred[:, 1], s=5, alpha=0.5, label="vy")

    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")

    plt.xlabel("true velocity")
    plt.ylabel("predicted velocity")
    plt.title("Prediction Scatter")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    cfg = load_config(ROOT / "config.yaml")

    processed_npz = ROOT / cfg["data"]["processed_npz"]
    output_dir = ROOT / cfg["output"].get("save_dir", "outputs")

    ckpt_path = output_dir / "checkpoints" / "krsrl_best.pt"
    result_dir = output_dir / "results"
    figure_dir = output_dir / "figures"

    ensure_dir(result_dir)
    ensure_dir(figure_dir)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[INFO] Loading processed data: {processed_npz}")
    data = load_npz(processed_npz)

    X_train, y_train = get_split_arrays(data, "train")
    X_val, y_val = get_split_arrays(data, "val")
    X_test, y_test = get_split_arrays(data, "test")

    print(f"[INFO] X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[INFO] X_val:   {X_val.shape}, y_val:   {y_val.shape}")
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

    X_proto_np = X_train[proto_idx]
    y_proto_np = y_train[proto_idx]

    print(f"[INFO] Loaded checkpoint: {ckpt_path}")
    print(f"[INFO] Best epoch: {ckpt['epoch']}")
    print(f"[INFO] Best val R2 in checkpoint: {ckpt['best_val_r2']:.4f}")
    print(f"[INFO] Prototypes: {len(proto_idx)}")

    sigma = cfg["model"].get("sigma", 1.0)

    X_proto = to_tensor(X_proto_np, device=device)
    y_proto = to_tensor(y_proto_np, device=device)

    X_train_t = to_tensor(X_train, device=device)
    y_train_t = to_tensor(y_train, device=device)

    X_val_t = to_tensor(X_val, device=device)
    y_val_t = to_tensor(y_val, device=device)

    X_test_t = to_tensor(X_test, device=device)
    y_test_t = to_tensor(y_test, device=device)

    print("[INFO] Evaluating train set...")
    train_metrics, train_pred = evaluate(
        encoder=encoder,
        X_eval=X_train_t,
        y_eval=y_train_t,
        X_proto=X_proto,
        y_proto=y_proto,
        sigma=sigma,
        chunk_size=1024,
    )

    print("[INFO] Evaluating val set...")
    val_metrics, val_pred = evaluate(
        encoder=encoder,
        X_eval=X_val_t,
        y_eval=y_val_t,
        X_proto=X_proto,
        y_proto=y_proto,
        sigma=sigma,
        chunk_size=1024,
    )

    print("[INFO] Evaluating test set...")
    test_metrics, test_pred = evaluate(
        encoder=encoder,
        X_eval=X_test_t,
        y_eval=y_test_t,
        X_proto=X_proto,
        y_proto=y_proto,
        sigma=sigma,
        chunk_size=1024,
    )

    results = {
        "checkpoint": str(ckpt_path),
        "best_epoch": int(ckpt["epoch"]),
        "best_val_r2_in_training": float(ckpt["best_val_r2"]),
        "num_prototypes": int(len(proto_idx)),
        "sigma": float(sigma),
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }

    save_json(results, result_dir / "eval_main.json")

    np.savez_compressed(
        result_dir / "eval_predictions.npz",
        y_train_true=y_train.astype(np.float32),
        y_train_pred=train_pred.astype(np.float32),
        y_val_true=y_val.astype(np.float32),
        y_val_pred=val_pred.astype(np.float32),
        y_test_true=y_test.astype(np.float32),
        y_test_pred=test_pred.astype(np.float32),
    )

    plot_velocity_trace(
        y_true=y_test,
        y_pred=test_pred,
        save_path=figure_dir / "test_velocity_trace.png",
        max_points=500,
    )

    plot_scatter(
        y_true=y_test,
        y_pred=test_pred,
        save_path=figure_dir / "test_pred_scatter.png",
    )

    print("[OK] Evaluation complete")
    print(f"[OK] Saved metrics to: {result_dir / 'eval_main.json'}")
    print(f"[OK] Saved predictions to: {result_dir / 'eval_predictions.npz'}")
    print(f"[OK] Saved figures to: {figure_dir}")

    print("\n========== Metrics ==========")
    print("[Train]", train_metrics)
    print("[Val]  ", val_metrics)
    print("[Test] ", test_metrics)


if __name__ == "__main__":
    main()
# Entry script: evaluate KRSRL model.
