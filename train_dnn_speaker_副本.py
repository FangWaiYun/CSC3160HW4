import argparse
from pathlib import Path
from typing import Dict

import numpy as np

from train_tidyvoicex import (
    list_tar_subset,
    extract_subset,
    compute_embeddings,
    split_train_val,
)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    Y = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def tanh_grad(x: np.ndarray) -> np.ndarray:
    t = np.tanh(x)
    return 1.0 - t * t


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, hidden_dim: int, lr: float, reg: float, epochs: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    N, D = X_train.shape
    classes = np.unique(y_train)
    C = int(classes.max() + 1)
    W1 = (rng.standard_normal((D, hidden_dim)).astype(np.float32) * 0.05)
    b1 = np.zeros((hidden_dim,), dtype=np.float32)
    W2 = (rng.standard_normal((hidden_dim, C)).astype(np.float32) * 0.05)
    b2 = np.zeros((C,), dtype=np.float32)
    Y = one_hot(y_train, C)

    for _ in range(epochs):
        z1 = X_train @ W1 + b1
        a1 = tanh(z1)
        logits = a1 @ W2 + b2
        P = softmax(logits)
        loss = -np.sum(Y * np.log(P + 1e-10)) / N + reg * (np.sum(W1 * W1) + np.sum(W2 * W2))

        dlogits = (P - Y) / N
        dW2 = a1.T @ dlogits + 2.0 * reg * W2
        db2 = dlogits.sum(axis=0)
        da1 = dlogits @ W2.T
        dz1 = da1 * tanh_grad(z1)
        dW1 = X_train.T @ dz1 + 2.0 * reg * W1
        db1 = dz1.sum(axis=0)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def mlp_forward(X: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    z1 = X @ params["W1"] + params["b1"]
    a1 = tanh(z1)
    logits = a1 @ params["W2"] + params["b2"]
    return logits


def mlp_embed(X: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    z1 = X @ params["W1"] + params["b1"]
    a1 = tanh(z1)
    return a1


def accuracy(X: np.ndarray, y: np.ndarray, params: Dict[str, np.ndarray]) -> float:
    logits = mlp_forward(X, params)
    pred = np.argmax(logits, axis=1)
    return float((pred == y).mean()) if y.size > 0 else 0.0


def centroid_metrics(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    classes = np.unique(y)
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
    return {"intra": intra, "inter": inter}


def main():
    parser = argparse.ArgumentParser(description="DNN speaker classification on TidyVoiceX subset")
    parser.add_argument("--train_tar", type=str, default="TidyVoiceX_ASV/TidyVoiceX_Train.tar.gz")
    parser.add_argument("--subset_speakers", type=int, default=2)
    parser.add_argument("--subset_files", type=int, default=3)
    parser.add_argument("--target_sr", type=int, default=16000)
    parser.add_argument("--use_deltas", type=int, default=2)
    parser.add_argument("--val_ratio", type=float, default=0.33)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workdir", type=str, default=".tidy_dnn_subset")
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
    acc_val = accuracy(X_val, y_val, params)

    # Baseline metrics on input embedding (MFCC mean)
    base_train = centroid_metrics(X_train, y_train)
    base_val = centroid_metrics(X_val, y_val)

    # DNN embedding metrics (hidden layer activations)
    Z_train = mlp_embed(X_train, params)
    Z_val = mlp_embed(X_val, params)
    dnn_train = centroid_metrics(Z_train, y_train)
    dnn_val = centroid_metrics(Z_val, y_val)

    print("DNN Val accuracy:", f"{acc_val:.4f}")
    print("Baseline (MFCC mean) intra/inter train:", f"{base_train['intra']:.4f}", f"{base_train['inter']:.4f}")
    print("Baseline (MFCC mean) intra/inter val:", f"{base_val['intra']:.4f}", f"{base_val['inter']:.4f}")
    print("DNN hidden embedding intra/inter train:", f"{dnn_train['intra']:.4f}", f"{dnn_train['inter']:.4f}")
    print("DNN hidden embedding intra/inter val:", f"{dnn_val['intra']:.4f}", f"{dnn_val['inter']:.4f}")


if __name__ == "__main__":
    main()
