import argparse
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np

from mfcc_features import load_wav, compute_mfcc, append_deltas
from train_tidyvoicex import list_tar_subset, extract_subset, compute_embeddings, split_train_val
from train_dnn_speaker import train_mlp, mlp_embed


def calibrate_threshold(Z_train: np.ndarray, y_train: np.ndarray, Z_val: np.ndarray, y_val: np.ndarray) -> float:
    def centroid_metrics(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        classes = np.unique(y)
        if classes.size < 2:
            return 0.0, 0.0
        centroids = []
        for c in classes:
            centroids.append(X[y == c].mean(axis=0))
        centroids = np.stack(centroids, axis=0)
        intra = 0.0
        cnt_intra = 0
        for i, c in enumerate(classes):
            diffs = X[y == c] - centroids[i]
            d = np.sqrt(np.sum(diffs * diffs, axis=1))
            if d.size > 0:
                intra += float(d.mean())
                cnt_intra += 1
        inter = 0.0
        cnt_inter = 0
        for i in range(centroids.shape[0]):
            for j in range(i + 1, centroids.shape[0]):
                d = centroids[i] - centroids[j]
                inter += float(np.sqrt(np.sum(d * d)))
                cnt_inter += 1
        intra = intra / cnt_intra if cnt_intra > 0 else 0.0
        inter = inter / cnt_inter if cnt_inter > 0 else 0.0
        return intra, inter

    intra_v, inter_v = centroid_metrics(Z_val, y_val)
    if inter_v <= 0.0:
        intra_t, inter_t = centroid_metrics(Z_train, y_train)
        intra_v, inter_v = intra_t, inter_t
    if inter_v <= 0.0:
        return float(intra_v)
    return 0.5 * (intra_v + inter_v)


def file_embedding(wav_path: str, target_sr: int, use_deltas: int, params: Dict[str, np.ndarray]) -> np.ndarray:
    w, sr = load_wav(wav_path, target_sr=target_sr)
    mfcc = compute_mfcc(w, sr)
    if use_deltas > 0:
        mfcc = append_deltas(mfcc, order=use_deltas)
    if mfcc.shape[0] == 0:
        return np.zeros((params["W1"].shape[0],), dtype=np.float32)
    seg = mfcc.mean(axis=0)[None, :].astype(np.float32)
    z = mlp_embed(seg, params)[0]
    return z.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Verify if three audios are from the same speaker using DNN embedding")
    parser.add_argument("wav1", type=str)
    parser.add_argument("wav2", type=str)
    parser.add_argument("wav3", type=str)
    parser.add_argument("--train_tar", type=str, default="TidyVoiceX_ASV/TidyVoiceX_Train.tar.gz")
    parser.add_argument("--subset_speakers", type=int, default=3)
    parser.add_argument("--subset_files", type=int, default=4)
    parser.add_argument("--target_sr", type=int, default=16000)
    parser.add_argument("--use_deltas", type=int, default=2)
    parser.add_argument("--val_ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workdir", type=str, default=".verify_three_work")
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--reg", type=float, default=1e-4)
    args = parser.parse_args()

    subset = list_tar_subset(args.train_tar, args.subset_speakers, args.subset_files)
    out_dir = Path(args.workdir)
    out_dir.mkdir(exist_ok=True)
    pairs = extract_subset(args.train_tar, str(out_dir), subset)
    X, y, _ = compute_embeddings(pairs, args.target_sr, args.use_deltas)
    if X.size == 0:
        print("No embeddings computed.")
        return
    X_train, y_train, X_val, y_val = split_train_val(X, y, val_ratio=args.val_ratio, seed=args.seed)
    params = train_mlp(X_train, y_train, args.hidden_dim, args.lr, args.reg, args.epochs, args.seed)

    Z_train = mlp_embed(X_train, params)
    Z_val = mlp_embed(X_val, params)
    tau = calibrate_threshold(Z_train, y_train, Z_val, y_val)
    print("Calibrated threshold (DNN hidden embedding Euclidean):", f"{tau:.6f}")

    e1 = file_embedding(args.wav1, args.target_sr, args.use_deltas, params)
    e2 = file_embedding(args.wav2, args.target_sr, args.use_deltas, params)
    e3 = file_embedding(args.wav3, args.target_sr, args.use_deltas, params)

    def dist(a: np.ndarray, b: np.ndarray) -> float:
        d = a - b
        return float(np.sqrt(np.sum(d * d)))

    d12 = dist(e1, e2)
    d13 = dist(e1, e3)
    d23 = dist(e2, e3)
    print("Distances:", f"d12={d12:.6f}", f"d13={d13:.6f}", f"d23={d23:.6f}")

    same12 = d12 < tau
    same13 = d13 < tau
    same23 = d23 < tau
    print("Same-speaker decisions:", f"(1,2)={same12}", f"(1,3)={same13}", f"(2,3)={same23}")


if __name__ == "__main__":
    main()

