import numpy as np


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    对二维 velocity 分别计算 R2，再取平均。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0)

    r2_each = 1.0 - ss_res / (ss_tot + eps)
    return float(np.mean(r2_each))


def rmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def cc_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    对每个输出维度分别计算 Pearson correlation，再取平均。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ccs = []

    for d in range(y_true.shape[1]):
        a = y_true[:, d]
        b = y_pred[:, d]

        a = a - a.mean()
        b = b - b.mean()

        denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)) + eps
        ccs.append(np.sum(a * b) / denom)

    return float(np.mean(ccs))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "r2": r2_score_np(y_true, y_pred),
        "rmse": rmse_np(y_true, y_pred),
        "cc": cc_np(y_true, y_pred),
    }
# R2, RMSE, and CC metrics.
