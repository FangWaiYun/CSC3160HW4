import argparse
import os
import tarfile
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np

from mfcc_features import load_wav, compute_mfcc, append_deltas


def list_tar_subset(tar_path: str, max_speakers: int, max_files_per_speaker: int) -> List[Tuple[str, str]]:
    res = []
    speakers: Dict[str, int] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            if len(parts) < 4:
                continue
            spk = parts[1]
            lang = parts[2]
            if not parts[-1].lower().endswith(".wav"):
                continue
            if spk not in speakers:
                if len(speakers) >= max_speakers:
                    continue
                speakers[spk] = 0
            if speakers[spk] >= max_files_per_speaker:
                continue
            res.append((spk, m.name))
            speakers[spk] += 1
    return res


def extract_subset(tar_path: str, out_dir: str, subset: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    os.makedirs(out_dir, exist_ok=True)
    pairs: List[Tuple[str, str]] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for spk, member_name in subset:
            m = tf.getmember(member_name)
            target = Path(out_dir) / Path(member_name).name
            with tf.extractfile(m) as f, open(target, "wb") as g:
                g.write(f.read())
            pairs.append((spk, str(target)))
    return pairs


def compute_embeddings(pairs: List[Tuple[str, str]], target_sr: int, use_deltas: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X = []
    y = []
    label_map: Dict[str, int] = {}
    next_label = 0
    durations = []
    for spk, wav in pairs:
        try:
            w, sr = load_wav(wav, target_sr=target_sr)
        except Exception:
            continue
        if w.size == 0:
            continue
        mfcc = compute_mfcc(w, sr)
        if use_deltas > 0:
            mfcc = append_deltas(mfcc, order=use_deltas)
        if mfcc.shape[0] == 0:
            continue
        emb = mfcc.mean(axis=0)
        X.append(emb)
        if spk not in label_map:
            label_map[spk] = next_label
            next_label += 1
        y.append(label_map[spk])
        durations.append(w.size / sr)
    if len(X) == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), label_map
    return np.vstack(X).astype(np.float32), np.array(y, dtype=np.int64), label_map


def split_train_val(X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)
    n_val = max(1, int(round(X.shape[0] * val_ratio)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    if train_idx.size == 0:
        train_idx = val_idx
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def fit_centroids(X: np.ndarray, y: np.ndarray) -> Dict[int, np.ndarray]:
    centroids: Dict[int, np.ndarray] = {}
    classes = np.unique(y)
    for c in classes:
        centroids[int(c)] = X[y == c].mean(axis=0)
    return centroids


def predict_nearest(X: np.ndarray, centroids: Dict[int, np.ndarray]) -> np.ndarray:
    classes = sorted(centroids.keys())
    C = np.stack([centroids[c] for c in classes], axis=0)
    diff = X[:, None, :] - C[None, :, :]
    dist = np.sum(diff * diff, axis=2)
    pred_idx = np.argmin(dist, axis=1)
    return np.array([classes[i] for i in pred_idx], dtype=np.int64)


def session_metrics(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    centroids = fit_centroids(X_train, y_train)
    y_pred = predict_nearest(X_val, centroids)
    acc = float((y_pred == y_val).mean()) if y_val.size > 0 else 0.0
    intra = 0.0
    inter = 0.0
    cnt_intra = 0
    cnt_inter = 0
    for c, mu in centroids.items():
        diffs = X_train[y_train == c] - mu
        d = np.sqrt(np.sum(diffs * diffs, axis=1))
        if d.size > 0:
            intra += float(d.mean())
            cnt_intra += 1
    keys = list(centroids.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = centroids[keys[i]] - centroids[keys[j]]
            inter += float(np.sqrt(np.sum(d * d)))
            cnt_inter += 1
    intra = intra / cnt_intra if cnt_intra > 0 else 0.0
    inter = inter / cnt_inter if cnt_inter > 0 else 0.0
    return {"val_accuracy": acc, "intra_class_dist": intra, "inter_class_dist": inter}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tar", type=str, default="TidyVoiceX_ASV/TidyVoiceX_Train.tar.gz")
    parser.add_argument("--subset_speakers", type=int, default=3)
    parser.add_argument("--subset_files", type=int, default=5)
    parser.add_argument("--target_sr", type=int, default=16000)
    parser.add_argument("--use_deltas", type=int, default=2)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workdir", type=str, default=".tidyvoicex_subset")
    args = parser.parse_args()

    subset = list_tar_subset(args.train_tar, args.subset_speakers, args.subset_files)
    if len(subset) == 0:
        print("No WAV files found in subset.")
        return
    out_dir = Path(args.workdir)
    out_dir.mkdir(exist_ok=True)
    pairs = extract_subset(args.train_tar, str(out_dir), subset)
    X, y, label_map = compute_embeddings(pairs, args.target_sr, args.use_deltas)
    if X.size == 0:
        print("No embeddings computed.")
        return
    X_train, y_train, X_val, y_val = split_train_val(X, y, val_ratio=args.val_ratio, seed=args.seed)
    m = session_metrics(X_train, y_train, X_val, y_val)
    print("Speakers:", len(label_map))
    print("Utterances:", len(y))
    print("Feature dim:", int(X.shape[1]))
    print("Train size:", int(X_train.shape[0]))
    print("Val size:", int(X_val.shape[0]))
    print("Val accuracy:", f"{m['val_accuracy']:.4f}")
    print("Intra-class dist:", f"{m['intra_class_dist']:.4f}")
    print("Inter-class dist:", f"{m['inter_class_dist']:.4f}")


if __name__ == "__main__":
    main()

