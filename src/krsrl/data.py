from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ArrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_npz(path: str | Path) -> Dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Processed data not found: {path}")

    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def get_split_arrays(
        data: Dict[str, np.ndarray],
        split: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if split not in ["train", "val", "test"]:
        raise ValueError(f"split must be train/val/test, got {split}")

    X = data["X"]
    y = data["y"]
    idx = data[f"{split}_idx"].astype(np.int64)

    return X[idx], y[idx]


def build_loader(
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool,
        num_workers: int = 0,
) -> DataLoader:
    dataset = ArrayDataset(X, y)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
    )


def to_tensor(
        x: np.ndarray,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.as_tensor(x, dtype=dtype, device=device)


def get_device(device_name: str = "cuda") -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def subset_by_first_minutes(
        X: np.ndarray,
        y: np.ndarray,
        minutes: float,
        bin_ms: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    用于 small-data 实验。
    例如 100 ms bin 时，1 分钟大约是 600 个样本。
    """
    samples_per_min = int(60 * 1000 / bin_ms)
    n = int(minutes * samples_per_min)
    n = min(n, len(X))

    return X[:n], y[:n]


def apply_missing_channels(
        X: np.ndarray,
        missing_channels: np.ndarray | list[int],
) -> np.ndarray:
    """
    将指定通道置零。
    注意：返回 copy，不修改原始 X。
    """
    X_new = X.copy()

    if len(missing_channels) > 0:
        X_new[:, missing_channels] = 0.0

    return X_new


def sample_missing_channels(
        n_channels: int,
        n_missing: int,
        seed: Optional[int] = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    if n_missing <= 0:
        return np.array([], dtype=np.int64)

    n_missing = min(n_missing, n_channels)
    return rng.choice(n_channels, size=n_missing, replace=False).astype(np.int64)
# Data loading and split utilities.
