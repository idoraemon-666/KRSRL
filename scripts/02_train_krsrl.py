import csv
import sys
from pathlib import Path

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
)
from src.krsrl.kernel import select_prototypes_by_velocity
from src.krsrl.model import build_encoder_from_config
from src.krsrl.train import train_one_epoch, evaluate, save_checkpoint
from src.krsrl.utils import load_config, ensure_dir, set_seed


def write_log_header(path: Path):
    ensure_dir(path.parent)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_loss_reg",
            "train_loss_k2n",
            "val_r2",
            "val_rmse",
            "val_cc",
            "best_val_r2",
        ])


def append_log(path: Path, row: dict):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            row["epoch"],
            row["train_loss"],
            row["train_loss_reg"],
            row["train_loss_k2n"],
            row["val_r2"],
            row["val_rmse"],
            row["val_cc"],
            row["best_val_r2"],
        ])


def main():
    cfg = load_config(ROOT / "config.yaml")

    seed = cfg["train"].get("seed", 42)
    set_seed(seed)

    processed_npz = ROOT / cfg["data"]["processed_npz"]
    output_dir = ROOT / cfg["output"].get("save_dir", "outputs")

    ckpt_dir = output_dir / "checkpoints"
    result_dir = output_dir / "results"

    ensure_dir(ckpt_dir)
    ensure_dir(result_dir)

    log_path = result_dir / "train_log.csv"
    best_ckpt_path = ckpt_dir / "krsrl_best.pt"
    last_ckpt_path = ckpt_dir / "krsrl_last.pt"

    print(f"[INFO] Loading processed data: {processed_npz}")
    data = load_npz(processed_npz)

    X_train, y_train = get_split_arrays(data, "train")
    X_val, y_val = get_split_arrays(data, "val")

    print(f"[INFO] X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[INFO] X_val:   {X_val.shape}, y_val:   {y_val.shape}")

    device = get_device(cfg["train"].get("device", "cuda"))
    print(f"[INFO] Device: {device}")

    batch_size = cfg["train"].get("batch_size", 128)
    epochs = cfg["train"].get("epochs", 100)
    lr = cfg["train"].get("lr", 0.001)
    weight_decay = cfg["train"].get("weight_decay", 0.0001)

    sigma = cfg["model"].get("sigma", 1.0)
    lambda_k2n = cfg["model"].get("lambda_k2n", 100.0)
    num_prototypes = cfg["model"].get("num_prototypes", 300)

    neural_sigma = cfg["model"].get("neural_sigma", 1.0)
    velocity_sigma = cfg["model"].get("velocity_sigma", 1.0)

    print("[INFO] Selecting prototypes by velocity clustering...")
    proto_idx = select_prototypes_by_velocity(
        y_train=y_train,
        num_prototypes=num_prototypes,
        seed=seed,
    )

    X_proto_np = X_train[proto_idx]
    y_proto_np = y_train[proto_idx]

    print(f"[INFO] Prototypes: {len(proto_idx)}")

    train_loader = build_loader(
        X=X_train,
        y=y_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    X_proto = to_tensor(X_proto_np, device=device)
    y_proto = to_tensor(y_proto_np, device=device)

    X_val_t = to_tensor(X_val, device=device)
    y_val_t = to_tensor(y_val, device=device)

    encoder = build_encoder_from_config(cfg).to(device)

    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    write_log_header(log_path)

    best_val_r2 = -1e9
    best_epoch = -1

    print("[INFO] Start training KRSRL...")

    for epoch in tqdm(range(1, epochs + 1), desc="Training"):
        train_logs = train_one_epoch(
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

        val_r2 = val_metrics["r2"]

        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_epoch = epoch

            save_checkpoint(
                path=best_ckpt_path,
                encoder=encoder,
                optimizer=optimizer,
                epoch=epoch,
                best_val_r2=best_val_r2,
                cfg=cfg,
                prototype_indices=proto_idx,
            )

        save_checkpoint(
            path=last_ckpt_path,
            encoder=encoder,
            optimizer=optimizer,
            epoch=epoch,
            best_val_r2=best_val_r2,
            cfg=cfg,
            prototype_indices=proto_idx,
        )

        log_row = {
            "epoch": epoch,
            "train_loss": train_logs["loss"],
            "train_loss_reg": train_logs["loss_reg"],
            "train_loss_k2n": train_logs["loss_k2n"],
            "val_r2": val_metrics["r2"],
            "val_rmse": val_metrics["rmse"],
            "val_cc": val_metrics["cc"],
            "best_val_r2": best_val_r2,
        }

        append_log(log_path, log_row)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"\n[Epoch {epoch:03d}] "
                f"loss={train_logs['loss']:.6f} | "
                f"reg={train_logs['loss_reg']:.6f} | "
                f"k2n={train_logs['loss_k2n']:.6f} | "
                f"val_r2={val_metrics['r2']:.4f} | "
                f"val_rmse={val_metrics['rmse']:.4f} | "
                f"val_cc={val_metrics['cc']:.4f} | "
                f"best={best_val_r2:.4f}@{best_epoch}"
            )

    print("[OK] Training complete")
    print(f"[OK] Best checkpoint: {best_ckpt_path}")
    print(f"[OK] Last checkpoint: {last_ckpt_path}")
    print(f"[OK] Train log: {log_path}")
    print(f"[OK] Best val R2: {best_val_r2:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
# Entry script: train minimal KRSRL model.
