import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.krsrl.utils import (
    load_config,
    ensure_dir,
    causal_moving_average,
    zscore_fit,
    zscore_apply,
)


def load_mat_file(mat_path: Path):
    """
    兼容普通 .mat 和 MATLAB v7.3 HDF5 .mat。
    Sabes Lab 数据通常可以用 h5py 读取。
    """
    try:
        return h5py.File(mat_path, "r"), "hdf5"
    except OSError:
        return sio.loadmat(mat_path), "scipy"


def read_array(mat_obj, backend: str, key: str) -> np.ndarray:
    if backend == "hdf5":
        arr = np.array(mat_obj[key])
        return np.squeeze(arr).T if arr.ndim == 2 else np.squeeze(arr)
    else:
        return np.squeeze(mat_obj[key])


def read_spike_times_from_ref(mat_obj, ref):
    """
    读取 HDF5 MATLAB cell 中的一个引用。
    """
    try:
        data = np.array(mat_obj[ref])
        return np.squeeze(data).astype(np.float64)
    except Exception:
        return np.array([], dtype=np.float64)


def extract_mua_from_hdf5(mat_obj, t: np.ndarray, bin_size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    从 spikes cell 中提取 MUA。
    典型 spikes 形状为 [n_units, n_channels]，例如 [5, 96]。
    对每个 channel，把该通道所有 unit 的 spike times 合并后分箱。
    """
    spikes = mat_obj["spikes"]
    spikes_shape = spikes.shape

    if len(spikes_shape) != 2:
        raise ValueError(f"Unexpected spikes shape: {spikes_shape}")

    n_units, n_channels = spikes_shape
    t_start = float(np.nanmin(t))
    t_end = float(np.nanmax(t))

    edges = np.arange(t_start, t_end + bin_size, bin_size)
    if len(edges) < 2:
        raise ValueError("Time vector too short or bin size too large.")

    X = np.zeros((len(edges) - 1, n_channels), dtype=np.float32)

    for ch in range(n_channels):
        ch_spikes = []

        for unit in range(n_units):
            ref = spikes[unit, ch]
            spike_times = read_spike_times_from_ref(mat_obj, ref)

            if spike_times.size > 0:
                spike_times = spike_times[np.isfinite(spike_times)]
                ch_spikes.append(spike_times)

        if len(ch_spikes) > 0:
            all_spikes = np.concatenate(ch_spikes)
            counts, _ = np.histogram(all_spikes, bins=edges)
            X[:, ch] = counts.astype(np.float32)

    bin_centers = (edges[:-1] + edges[1:]) / 2.0
    return X, bin_centers.astype(np.float32)


def extract_mua_from_scipy(mat_obj: dict, t: np.ndarray, bin_size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    兼容非 HDF5 .mat。
    如果你的 .mat 是普通 MATLAB 格式，spikes 往往是 object array。
    """
    spikes = mat_obj["spikes"]
    spikes = np.squeeze(spikes)

    if spikes.ndim != 2:
        raise ValueError(f"Unexpected spikes shape: {spikes.shape}")

    n_units, n_channels = spikes.shape

    t_start = float(np.nanmin(t))
    t_end = float(np.nanmax(t))

    edges = np.arange(t_start, t_end + bin_size, bin_size)
    X = np.zeros((len(edges) - 1, n_channels), dtype=np.float32)

    for ch in range(n_channels):
        ch_spikes = []

        for unit in range(n_units):
            spike_times = np.squeeze(spikes[unit, ch]).astype(np.float64)

            if spike_times.size > 0:
                spike_times = spike_times[np.isfinite(spike_times)]
                ch_spikes.append(spike_times)

        if len(ch_spikes) > 0:
            all_spikes = np.concatenate(ch_spikes)
            counts, _ = np.histogram(all_spikes, bins=edges)
            X[:, ch] = counts.astype(np.float32)

    bin_centers = (edges[:-1] + edges[1:]) / 2.0
    return X, bin_centers.astype(np.float32)


def build_velocity_from_position(
        t_raw: np.ndarray,
        pos_raw: np.ndarray,
        bin_centers: np.ndarray,
) -> np.ndarray:
    """
    将原始位置插值到 bin center，再离散求导得到速度。
    默认使用二维位置。
    """
    t_raw = np.squeeze(t_raw).astype(np.float64)

    if pos_raw.ndim == 1:
        raise ValueError("Position array must have at least 2 dimensions.")

    if pos_raw.shape[0] <= pos_raw.shape[1]:
        pos = pos_raw
    else:
        pos = pos_raw.T

    pos = pos[:2].astype(np.float64)

    pos_binned = np.zeros((len(bin_centers), 2), dtype=np.float64)

    for d in range(2):
        valid = np.isfinite(pos[d]) & np.isfinite(t_raw)
        pos_binned[:, d] = np.interp(bin_centers, t_raw[valid], pos[d, valid])

    dt = np.median(np.diff(bin_centers))
    velocity = np.gradient(pos_binned, dt, axis=0)

    return velocity.astype(np.float32)


def make_chronological_split(n_samples: int, train_ratio: float, val_ratio: float):
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, n_samples)

    return train_idx, val_idx, test_idx


def main():
    cfg = load_config(ROOT / "config.yaml")

    raw_mat = ROOT / cfg["data"]["raw_mat"]
    processed_npz = ROOT / cfg["data"]["processed_npz"]

    position_key = cfg["data"].get("position_key", "cursor_pos")
    bin_ms = cfg["data"].get("bin_ms", 100)
    smooth_points = cfg["data"].get("smooth_points", 5)

    train_ratio = cfg["data"].get("train_ratio", 0.6)
    val_ratio = cfg["data"].get("val_ratio", 0.2)

    zscore_x = cfg["data"].get("zscore_x", True)
    zscore_y = cfg["data"].get("zscore_y", False)

    bin_size = bin_ms / 1000.0

    if not raw_mat.exists():
        raise FileNotFoundError(f"Raw mat file not found: {raw_mat}")

    print(f"[INFO] Loading mat file: {raw_mat}")
    mat_obj, backend = load_mat_file(raw_mat)
    print(f"[INFO] Backend: {backend}")

    t_raw = read_array(mat_obj, backend, "t")
    pos_raw = read_array(mat_obj, backend, position_key)

    print(f"[INFO] t shape: {t_raw.shape}")
    print(f"[INFO] {position_key} shape: {pos_raw.shape}")

    print("[INFO] Building MUA features...")
    if backend == "hdf5":
        X, bin_centers = extract_mua_from_hdf5(mat_obj, t_raw, bin_size)
    else:
        X, bin_centers = extract_mua_from_scipy(mat_obj, t_raw, bin_size)

    print("[INFO] Building hand velocity labels...")
    y = build_velocity_from_position(t_raw, pos_raw, bin_centers)

    min_len = min(len(X), len(y), len(bin_centers))
    X = X[:min_len]
    y = y[:min_len]
    bin_centers = bin_centers[:min_len]

    print("[INFO] Applying causal moving average...")
    X = causal_moving_average(X, smooth_points)

    train_idx, val_idx, test_idx = make_chronological_split(
        n_samples=len(X),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    x_mean = np.zeros((1, X.shape[1]), dtype=np.float32)
    x_std = np.ones((1, X.shape[1]), dtype=np.float32)

    y_mean = np.zeros((1, y.shape[1]), dtype=np.float32)
    y_std = np.ones((1, y.shape[1]), dtype=np.float32)

    if zscore_x:
        x_mean, x_std = zscore_fit(X[train_idx])
        X = zscore_apply(X, x_mean, x_std).astype(np.float32)

    if zscore_y:
        y_mean, y_std = zscore_fit(y[train_idx])
        y = zscore_apply(y, y_mean, y_std).astype(np.float32)

    ensure_dir(processed_npz.parent)

    np.savez_compressed(
        processed_npz,
        X=X.astype(np.float32),
        y=y.astype(np.float32),
        t=bin_centers.astype(np.float32),
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        x_mean=x_mean.astype(np.float32),
        x_std=x_std.astype(np.float32),
        y_mean=y_mean.astype(np.float32),
        y_std=y_std.astype(np.float32),
        position_key=position_key,
        bin_ms=bin_ms,
        smooth_points=smooth_points,
    )

    print("[OK] Preprocessing complete")
    print(f"[OK] Saved to: {processed_npz}")
    print(f"[INFO] X shape: {X.shape}")
    print(f"[INFO] y shape: {y.shape}")
    print(f"[INFO] train/val/test: {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")


if __name__ == "__main__":
    main()
# Entry script: preprocess Sabes data into processed NPZ.
