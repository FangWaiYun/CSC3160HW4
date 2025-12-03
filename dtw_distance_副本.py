import argparse
from typing import Callable, Tuple

import numpy as np


def dtw_distance(
    seq1: np.ndarray,
    seq2: np.ndarray,
    dist_func: Callable[[np.ndarray, np.ndarray], float] = None,
) -> Tuple[float, np.ndarray]:
    """
    Compute DTW alignment between two feature sequences and return normalized distance.

    Parameters
    ----------
    seq1 : np.ndarray
        First sequence of shape [T1, D]. If 1-D, it is treated as [T1, 1].
    seq2 : np.ndarray
        Second sequence of shape [T2, D]. If 1-D, it is treated as [T2, 1].
    dist_func : Callable[[np.ndarray, np.ndarray], float], optional
        Distance function between two D-dimensional vectors. If None, Euclidean
        distance is used.

    Returns
    -------
    total_distance : float
        DTW distance normalized by the path length.
    path : np.ndarray
        Integer array of shape [L, 2], where each row (i, j) indicates indices on
        the optimal alignment path.

    Raises
    ------
    ValueError
        If any input sequence is empty.
    """
    if seq1.ndim == 1:
        seq1 = seq1[:, None]
    if seq2.ndim == 1:
        seq2 = seq2[:, None]
    if seq1.size == 0 or seq2.size == 0:
        raise ValueError("Input sequences must be non-empty")
    T1, D1 = seq1.shape
    T2, D2 = seq2.shape
    if D1 != D2:
        raise ValueError("Feature dimensions of seq1 and seq2 must match")

    if dist_func is None:
        diff = seq1[:, None, :] - seq2[None, :, :]
        local_dist = np.sqrt(np.sum(diff * diff, axis=2))
    else:
        local_dist = np.empty((T1, T2), dtype=np.float32)
        for i in range(T1):
            for j in range(T2):
                local_dist[i, j] = float(dist_func(seq1[i], seq2[j]))

    cost = np.full((T1, T2), np.inf, dtype=np.float64)
    cost[0, 0] = local_dist[0, 0]

    for j in range(1, T2):
        cost[0, j] = local_dist[0, j] + cost[0, j - 1]
    for i in range(1, T1):
        cost[i, 0] = local_dist[i, 0] + cost[i - 1, 0]

    for i in range(1, T1):
        for j in range(1, T2):
            prev = min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
            cost[i, j] = local_dist[i, j] + prev

    i, j = T1 - 1, T2 - 1
    path = []
    path.append((i, j))
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            candidates = (
                (cost[i - 1, j], i - 1, j),
                (cost[i, j - 1], i, j - 1),
                (cost[i - 1, j - 1], i - 1, j - 1),
            )
            _, i, j = min(candidates, key=lambda x: x[0])
        path.append((i, j))
    path.reverse()
    path_arr = np.array(path, dtype=np.int64)

    total_distance = float(cost[T1 - 1, T2 - 1]) / float(len(path))
    return total_distance, path_arr


def dtw_alignment(seq1: np.ndarray, seq2: np.ndarray, path: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample sequences along a DTW path to obtain aligned sequences of equal length.

    Parameters
    ----------
    seq1 : np.ndarray
        Sequence of shape [T1, D] or [T1].
    seq2 : np.ndarray
        Sequence of shape [T2, D] or [T2].
    path : np.ndarray
        Integer array of shape [L, 2] containing DTW alignment indices.

    Returns
    -------
    aligned1 : np.ndarray
        Resampled sequence of shape [L, D].
    aligned2 : np.ndarray
        Resampled sequence of shape [L, D].
    """
    if seq1.ndim == 1:
        seq1 = seq1[:, None]
    if seq2.ndim == 1:
        seq2 = seq2[:, None]
    aligned1 = seq1[path[:, 0]]
    aligned2 = seq2[path[:, 1]]
    return aligned1, aligned2


def _demo():
    parser = argparse.ArgumentParser(description="DTW distance demo with simple sequences")
    parser.add_argument("--length1", type=int, default=100, help="Length of first sequence")
    parser.add_argument("--length2", type=int, default=120, help="Length of second sequence")
    parser.add_argument("--freq", type=float, default=5.0, help="Sine frequency in Hz-equivalent")
    parser.add_argument("--shift", type=float, default=0.05, help="Phase/time shift for second sequence")
    args = parser.parse_args()

    t1 = np.linspace(0.0, 1.0, args.length1)
    t2 = np.linspace(0.0, 1.2, args.length2) + args.shift
    seq1 = np.sin(2.0 * np.pi * args.freq * t1)[:, None]
    seq2 = np.sin(2.0 * np.pi * args.freq * t2)[:, None]

    dist, path = dtw_distance(seq1, seq2)
    print(f"DTW normalized distance: {dist:.6f}")
    print(f"Path length: {len(path)}")

    aligned1, aligned2 = dtw_alignment(seq1, seq2, path)
    print(f"Aligned shapes: {aligned1.shape}, {aligned2.shape}")
    print(f"First 5 path points: {path[:5].tolist()}")


if __name__ == "__main__":
    _demo()

