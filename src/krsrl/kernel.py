from typing import Optional

import numpy as np
import torch
from sklearn.cluster import KMeans


def pairwise_sq_dists(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    a: [B, D]
    b: [K, D]
    return: [B, K]
    """
    a2 = torch.sum(a * a, dim=1, keepdim=True)
    b2 = torch.sum(b * b, dim=1, keepdim=True).T

    dist2 = a2 + b2 - 2.0 * (a @ b.T)
    return torch.clamp(dist2, min=0.0)


def gaussian_kernel(
        z_query: torch.Tensor,
        z_proto: torch.Tensor,
        sigma: float = 1.0,
) -> torch.Tensor:
    dist2 = pairwise_sq_dists(z_query, z_proto)
    return torch.exp(-dist2 / (2.0 * sigma * sigma))


def kernel_regression(
        z_query: torch.Tensor,
        z_proto: torch.Tensor,
        y_proto: torch.Tensor,
        sigma: float = 1.0,
        eps: float = 1e-8,
) -> torch.Tensor:
    """
    表征空间核回归：

    y_hat = sum_j y_j k(z, z_j) / sum_j k(z, z_j)
    """
    weights = gaussian_kernel(z_query, z_proto, sigma=sigma)
    denom = torch.sum(weights, dim=1, keepdim=True) + eps

    y_pred = weights @ y_proto / denom
    return y_pred


@torch.no_grad()
def kernel_predict_in_chunks(
        encoder: torch.nn.Module,
        X_query: torch.Tensor,
        X_proto: torch.Tensor,
        y_proto: torch.Tensor,
        sigma: float = 1.0,
        chunk_size: int = 1024,
) -> torch.Tensor:
    """
    评估阶段分块预测，避免一次性占太多显存。
    """
    encoder.eval()

    z_proto = encoder(X_proto)
    preds = []

    for start in range(0, len(X_query), chunk_size):
        end = min(start + chunk_size, len(X_query))

        z_query = encoder(X_query[start:end])
        y_pred = kernel_regression(
            z_query=z_query,
            z_proto=z_proto,
            y_proto=y_proto,
            sigma=sigma,
        )

        preds.append(y_pred)

    return torch.cat(preds, dim=0)


def select_prototypes_by_velocity(
        y_train: np.ndarray,
        num_prototypes: int,
        seed: int = 42,
) -> np.ndarray:
    """
    按 velocity clustering 选择 prototype。
    论文中 memory bank aggregation 里 velocity clustering 效果较稳。

    返回的是训练集内部的索引。
    """
    n_samples = len(y_train)

    if num_prototypes <= 0 or num_prototypes >= n_samples:
        return np.arange(n_samples, dtype=np.int64)

    kmeans = KMeans(
        n_clusters=num_prototypes,
        random_state=seed,
        n_init=10,
    )
    labels = kmeans.fit_predict(y_train)
    centers = kmeans.cluster_centers_

    selected = []

    for k in range(num_prototypes):
        idx = np.where(labels == k)[0]

        if len(idx) == 0:
            continue

        dists = np.sum((y_train[idx] - centers[k]) ** 2, axis=1)
        chosen = idx[np.argmin(dists)]
        selected.append(chosen)

    selected = np.array(selected, dtype=np.int64)

    if len(selected) < num_prototypes:
        rng = np.random.default_rng(seed)
        rest = np.setdiff1d(np.arange(n_samples), selected)
        extra = rng.choice(
            rest,
            size=num_prototypes - len(selected),
            replace=False,
        )
        selected = np.concatenate([selected, extra.astype(np.int64)])

    return selected.astype(np.int64)


def select_prototypes_random(
        n_samples: int,
        num_prototypes: int,
        seed: Optional[int] = 42,
) -> np.ndarray:
    if num_prototypes <= 0 or num_prototypes >= n_samples:
        return np.arange(n_samples, dtype=np.int64)

    rng = np.random.default_rng(seed)
    return rng.choice(
        n_samples,
        size=num_prototypes,
        replace=False,
    ).astype(np.int64)
# Kernel regression and prototype selection.
