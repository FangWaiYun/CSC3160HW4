import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from mfcc_features import load_wav, compute_mfcc, append_deltas
from dtw_distance import dtw_distance
from train_tidyvoicex import list_tar_subset, extract_subset
from train_dnn_speaker import train_mlp, mlp_forward


def collect_all(tar_path: str) -> Dict[str, List[str]]:
    import tarfile
    spk2files: Dict[str, List[str]] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            p = Path(m.name)
            if len(p.parts) < 4:
                continue
            if not p.name.lower().endswith(".wav"):
                continue
            spk = p.parts[1]
            spk2files.setdefault(spk, []).append(m.name)
    return spk2files


def extract_for_experiment(tar_path: str, workdir: str, spk2files: Dict[str, List[str]], max_speakers: int = None, max_tests_per_spk: int = None) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    # enrollment: first file per speaker; tests: remaining
    enroll: List[Tuple[str, str]] = []
    tests: List[Tuple[str, str]] = []
    pairs: List[Tuple[str, str]] = []
    subset: List[Tuple[str, str]] = []
    count_spk = 0
    for spk, files in spk2files.items():
        if len(files) < 2:
            continue
        if max_speakers is not None and count_spk >= max_speakers:
            break
        subset.append((spk, files[0]))
        tests_added = 0
        for f in files[1:]:
            if max_tests_per_spk is not None and tests_added >= max_tests_per_spk:
                break
            subset.append((spk, f))
            tests_added += 1
        count_spk += 1
    extracted = extract_subset(tar_path, workdir, subset)
    # Build enroll/tests
    first_seen: Dict[str, bool] = {}
    for spk, local in extracted:
        if not first_seen.get(spk, False):
            enroll.append((spk, local))
            first_seen[spk] = True
        else:
            tests.append((spk, local))
    return enroll, tests


def dtw_classify(enroll: List[Tuple[str, str]], tests: List[Tuple[str, str]], target_sr: int, use_deltas: int) -> Tuple[float, int, int]:
    # Precompute enrollment sequences
    enroll_feats: Dict[str, np.ndarray] = {}
    for spk, path in enroll:
        w, sr = load_wav(path, target_sr=target_sr)
        mfcc = compute_mfcc(w, sr)
        if use_deltas > 0:
            mfcc = append_deltas(mfcc, order=use_deltas)
        enroll_feats[spk] = mfcc
    total = 0
    correct = 0
    for spk_true, path in tests:
        w, sr = load_wav(path, target_sr=target_sr)
        mfcc = compute_mfcc(w, sr)
        if use_deltas > 0:
            mfcc = append_deltas(mfcc, order=use_deltas)
        best_spk = None
        best_dist = float("inf")
        for spk_ref, seq_ref in enroll_feats.items():
            if mfcc.shape[0] == 0 or seq_ref.shape[0] == 0:
                continue
            dist, _ = dtw_distance(mfcc, seq_ref)
            if dist < best_dist:
                best_dist = dist
                best_spk = spk_ref
        if best_spk is not None:
            total += 1
            if best_spk == spk_true:
                correct += 1
    acc = float(correct) / float(total) if total > 0 else 0.0
    return acc, correct, total


def dnn_classify(train_pairs: List[Tuple[str, str]], test_pairs: List[Tuple[str, str]], target_sr: int, use_deltas: int, hidden_dim: int, epochs: int, lr: float, reg: float, seed: int) -> Tuple[float, int, int]:
    # Build embeddings
    def emb_of(path: str) -> np.ndarray:
        w, sr = load_wav(path, target_sr=target_sr)
        mfcc = compute_mfcc(w, sr)
        if use_deltas > 0:
            mfcc = append_deltas(mfcc, order=use_deltas)
        if mfcc.shape[0] == 0:
            return np.zeros((use_deltas * 13 + 13,), dtype=np.float32)
        return mfcc.mean(axis=0).astype(np.float32)

    spk_map: Dict[str, int] = {}
    next_id = 0
    X_train = []
    y_train = []
    for spk, path in train_pairs:
        if spk not in spk_map:
            spk_map[spk] = next_id
            next_id += 1
        X_train.append(emb_of(path))
        y_train.append(spk_map[spk])
    X_train = np.vstack(X_train).astype(np.float32)
    y_train = np.array(y_train, dtype=np.int64)

    X_test = []
    y_test = []
    for spk, path in test_pairs:
        if spk not in spk_map:
            continue
        X_test.append(emb_of(path))
        y_test.append(spk_map[spk])
    if len(X_test) == 0 or len(X_train) == 0:
        return 0.0, 0, 0
    X_test = np.vstack(X_test).astype(np.float32)
    y_test = np.array(y_test, dtype=np.int64)

    params = train_mlp(X_train, y_train, hidden_dim, lr, reg, epochs, seed)
    logits = mlp_forward(X_test, params)
    pred = np.argmax(logits, axis=1)
    correct = int((pred == y_test).sum())
    total = int(y_test.size)
    acc = float(correct) / float(total) if total > 0 else 0.0
    return acc, correct, total


def main():
    parser = argparse.ArgumentParser(description="Compare DTW vs DNN on full dataset (speaker ID)")
    parser.add_argument("--train_tar", type=str, default="TidyVoiceX_ASV/TidyVoiceX_Train.tar.gz")
    parser.add_argument("--workdir", type=str, default=".compare_full")
    parser.add_argument("--target_sr", type=int, default=16000)
    parser.add_argument("--use_deltas", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_speakers", type=int, default=50)
    parser.add_argument("--max_tests_per_spk", type=int, default=5)
    args = parser.parse_args()

    spk2files = collect_all(args.train_tar)
    enroll, tests = extract_for_experiment(args.train_tar, args.workdir, spk2files, args.max_speakers, args.max_tests_per_spk)
    print("Speakers sampled:", len(set([s for s, _ in enroll])))
    print("Enrollment files:", len(enroll))
    print("Test files:", len(tests))

    acc_dtw, c_dtw, n_dtw = dtw_classify(enroll, tests, args.target_sr, args.use_deltas)
    print("DTW classification:", f"acc={acc_dtw:.4f}", f"correct={c_dtw}", f"total={n_dtw}")

    # For DNN, use remaining tests as train (excluding the single enrollment per speaker) and evaluate on enrollment set
    acc_dnn, c_dnn, n_dnn = dnn_classify(tests, enroll, args.target_sr, args.use_deltas, args.hidden_dim, args.epochs, args.lr, args.reg, args.seed)
    print("DNN classification (train on tests, eval on enroll):", f"acc={acc_dnn:.4f}", f"correct={c_dnn}", f"total={n_dnn}")


if __name__ == "__main__":
    main()
