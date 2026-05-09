from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from src.krsrl.kernel import kernel_regression, kernel_predict_in_chunks
from src.krsrl.loss import total_krsrl_loss
from src.krsrl.metrics import compute_metrics
from src.krsrl.utils import ensure_dir


def train_one_epoch(
        encoder: torch.nn.Module,
        loader,
        optimizer: torch.optim.Optimizer,
        X_proto: torch.Tensor,
        y_proto: torch.Tensor,
        sigma: float,
        lambda_k2n: float,
        device: torch.device,
        neural_sigma: float = 1.0,
        velocity_sigma: float = 1.0,
) -> Dict[str, float]:
    encoder.train()

    total_loss = 0.0
    total_reg = 0.0
    total_k2n = 0.0
    n_batches = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        z_query = encoder(X_batch)
        z_proto = encoder(X_proto)

        y_pred = kernel_regression(
            z_query=z_query,
            z_proto=z_proto,
            y_proto=y_proto,
            sigma=sigma,
        )

        # 构造 batch 内配对，用于 K2N loss
        batch_size = X_batch.shape[0]
        perm = torch.randperm(batch_size, device=device)

        z_i = z_query
        z_j = z_query[perm]
        y_i = y_batch
        y_j = y_batch[perm]

        loss, logs = total_krsrl_loss(
            y_pred=y_pred,
            y_true=y_batch,
            z_i=z_i,
            z_j=z_j,
            y_i=y_i,
            y_j=y_j,
            lambda_k2n=lambda_k2n,
            neural_sigma=neural_sigma,
            velocity_sigma=velocity_sigma,
        )

        loss.backward()
        optimizer.step()

        total_loss += logs["loss"]
        total_reg += logs["loss_reg"]
        total_k2n += logs["loss_k2n"]
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "loss_reg": total_reg / max(n_batches, 1),
        "loss_k2n": total_k2n / max(n_batches, 1),
    }


@torch.no_grad()
def evaluate(
        encoder: torch.nn.Module,
        X_eval: torch.Tensor,
        y_eval: torch.Tensor,
        X_proto: torch.Tensor,
        y_proto: torch.Tensor,
        sigma: float,
        chunk_size: int = 1024,
) -> Tuple[Dict[str, float], np.ndarray]:
    encoder.eval()

    y_pred = kernel_predict_in_chunks(
        encoder=encoder,
        X_query=X_eval,
        X_proto=X_proto,
        y_proto=y_proto,
        sigma=sigma,
        chunk_size=chunk_size,
    )

    y_true_np = y_eval.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()

    metrics = compute_metrics(y_true_np, y_pred_np)

    return metrics, y_pred_np


def save_checkpoint(
        path: str | Path,
        encoder: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_val_r2: float,
        cfg: dict,
        prototype_indices: np.ndarray,
) -> None:
    path = Path(path)
    ensure_dir(path.parent)

    torch.save(
        {
            "epoch": epoch,
            "model_state": encoder.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_r2": best_val_r2,
            "cfg": cfg,
            "prototype_indices": prototype_indices,
        },
        path,
    )


def load_checkpoint(
        path: str | Path,
        encoder: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        map_location: str | torch.device = "cpu",
) -> dict:
    ckpt = torch.load(path, map_location=map_location)
    encoder.load_state_dict(ckpt["model_state"])

    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    return ckpt
# Training loop utilities.
