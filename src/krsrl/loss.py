import torch
import torch.nn.functional as F


def regression_loss(
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
) -> torch.Tensor:
    return F.mse_loss(y_pred, y_true)


def gaussian_similarity(
        a: torch.Tensor,
        b: torch.Tensor,
        sigma: float = 1.0,
) -> torch.Tensor:
    """
    逐样本配对相似度。
    a, b: [B, D]
    return: [B]
    """
    dist2 = torch.sum((a - b) ** 2, dim=1)
    return torch.exp(-dist2 / (2.0 * sigma * sigma))


def k2n_loss(
        z_i: torch.Tensor,
        z_j: torch.Tensor,
        y_i: torch.Tensor,
        y_j: torch.Tensor,
        neural_sigma: float = 1.0,
        velocity_sigma: float = 1.0,
) -> torch.Tensor:
    """
    K2N constraint:

    运动学相似度 w_ij 约束神经表征相似度 w_hat_ij。
    """
    w_y = gaussian_similarity(y_i, y_j, sigma=velocity_sigma)
    w_z = gaussian_similarity(z_i, z_j, sigma=neural_sigma)

    return F.mse_loss(w_z, w_y)


def total_krsrl_loss(
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        z_i: torch.Tensor,
        z_j: torch.Tensor,
        y_i: torch.Tensor,
        y_j: torch.Tensor,
        lambda_k2n: float = 100.0,
        neural_sigma: float = 1.0,
        velocity_sigma: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    loss_reg = regression_loss(y_pred, y_true)

    loss_k2n = k2n_loss(
        z_i=z_i,
        z_j=z_j,
        y_i=y_i,
        y_j=y_j,
        neural_sigma=neural_sigma,
        velocity_sigma=velocity_sigma,
    )

    loss = loss_reg + lambda_k2n * loss_k2n

    logs = {
        "loss": float(loss.detach().cpu()),
        "loss_reg": float(loss_reg.detach().cpu()),
        "loss_k2n": float(loss_k2n.detach().cpu()),
    }

    return loss, logs
# K2N loss and regression loss.
