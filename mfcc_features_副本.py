import argparse
from typing import Tuple, Optional

import numpy as np
from scipy.fft import dct


def load_wav(path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """
    Load a mono WAV file and optionally resample to a target sample rate.

    Parameters
    ----------
    path : str
        File path to the WAV file on disk.
    target_sr : int, optional
        Target sampling rate in Hz. If the input file's sampling rate differs,
        the audio is resampled to this rate. Default is 16000.

    Returns
    -------
    waveform : np.ndarray
        1-D float32 waveform array in range approximately [-1, 1].
    sr : int
        The actual sampling rate in Hz of the returned waveform (equals target_sr
        if resampling occurred).

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If the loaded audio is empty.
    """
    try:
        import soundfile as sf
        data, sr = sf.read(path, always_2d=False)
    except Exception:
        try:
            import librosa
            data, sr = librosa.load(path, sr=None, mono=True)
        except Exception:
            import wave
            import struct
            with wave.open(path, "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                n_frames = wf.getnframes()
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(n_frames)
            if sampwidth == 2:
                fmt = "<" + str(len(raw) // 2) + "h"
                ints = np.array(struct.unpack(fmt, raw), dtype=np.int16)
                data = ints.astype(np.float32) / 32768.0
            else:
                arr = np.frombuffer(raw, dtype=np.uint8)
                data = arr.astype(np.float32)
                data = (data - 128.0) / 128.0
            if n_channels > 1:
                data = data.reshape(-1, n_channels).mean(axis=1)
    if data is None:
        raise ValueError("Failed to read audio data.")
    if data.ndim == 2:
        data = np.mean(data, axis=1)
    if data.size == 0:
        raise ValueError("Loaded audio is empty.")
    data = data.astype(np.float32)
    if sr != target_sr:
        try:
            import librosa
            data = librosa.resample(y=data, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        except Exception:
            from scipy.signal import resample_poly
            g = np.gcd(sr, target_sr)
            up = target_sr // g
            down = sr // g
            data = resample_poly(data, up, down).astype(np.float32)
            sr = target_sr
    return data.astype(np.float32), sr


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def compute_mfcc(
    waveform: np.ndarray,
    sr: int,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    n_mels: int = 40,
    n_mfcc: int = 13,
    pre_emphasis: float = 0.97,
) -> np.ndarray:
    """
    Compute MFCC features from a waveform using a standard pipeline.

    Steps
    -----
    a) Pre-emphasis: y[t] = x[t] - pre_emphasis * x[t-1]
    b) Framing with Hamming window (frame_length_ms, frame_shift_ms)
    c) Per-frame FFT to obtain power spectrum
    d) Mel filterbank (n_mels triangular filters)
    e) Log energies of filterbank outputs
    f) DCT-II with orthonormalization; take first n_mfcc coefficients

    Parameters
    ----------
    waveform : np.ndarray
        1-D float waveform array.
    sr : int
        Sampling rate in Hz.
    frame_length_ms : float, optional
        Frame length in milliseconds. Default is 25.0 ms.
    frame_shift_ms : float, optional
        Frame shift (hop size) in milliseconds. Default is 10.0 ms.
    n_mels : int, optional
        Number of Mel filters. Default is 40.
    n_mfcc : int, optional
        Number of MFCC coefficients to return. Default is 13.
    pre_emphasis : float, optional
        Pre-emphasis coefficient. Default is 0.97.

    Returns
    -------
    np.ndarray
        MFCC matrix of shape [num_frames, n_mfcc] with dtype float32. Returns an
        empty array with shape [0, n_mfcc] if the signal is too short for a frame.

    Raises
    ------
    ValueError
        If inputs are invalid (e.g., non-positive frame sizes).
    """
    if waveform is None or waveform.size == 0:
        return np.empty((0, n_mfcc), dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError("waveform must be a 1-D array")
    frame_length = int(round(frame_length_ms * sr / 1000.0))
    frame_shift = int(round(frame_shift_ms * sr / 1000.0))
    if frame_length <= 0 or frame_shift <= 0:
        raise ValueError("frame_length_ms and frame_shift_ms must be positive")

    if pre_emphasis is not None and pre_emphasis > 0.0:
        emphasized = np.empty_like(waveform, dtype=np.float32)
        emphasized[0] = waveform[0]
        emphasized[1:] = waveform[1:] - pre_emphasis * waveform[:-1]
    else:
        emphasized = waveform.astype(np.float32)

    if emphasized.size < frame_length:
        return np.empty((0, n_mfcc), dtype=np.float32)

    num_frames = 1 + (emphasized.size - frame_length) // frame_shift
    window = np.hamming(frame_length).astype(np.float32)

    n_fft = int(2 ** np.ceil(np.log2(frame_length)))
    num_bins = n_fft // 2 + 1

    frames = np.empty((num_frames, frame_length), dtype=np.float32)
    for i in range(num_frames):
        start = i * frame_shift
        end = start + frame_length
        frames[i] = emphasized[start:end]
    frames *= window[None, :]

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power_spec = (np.abs(spectrum) ** 2) / float(n_fft)

    f_max = sr / 2.0
    mel_min = _hz_to_mel(np.array([0.0]))[0]
    mel_max = _hz_to_mel(np.array([f_max]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor(hz_points * n_fft / sr).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft // 2)

    filterbank = np.zeros((n_mels, num_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left = bin_points[m - 1]
        center = bin_points[m]
        right = bin_points[m + 1]
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        for k in range(left, center):
            filterbank[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, right):
            filterbank[m - 1, k] = (right - k) / float(right - center)

    mel_energies = np.dot(power_spec, filterbank.T)
    mel_energies = np.maximum(mel_energies, 1e-10)
    log_mel = np.log(mel_energies)

    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return mfcc.astype(np.float32)


def append_deltas(mfcc: np.ndarray, order: int = 2) -> np.ndarray:
    """
    Append delta and delta-delta features to MFCCs.

    Parameters
    ----------
    mfcc : np.ndarray
        MFCC matrix of shape [T, D].
    order : int, optional
        Highest delta order to append. 0 returns MFCC only, 1 appends Δ, 2 appends
        both Δ and ΔΔ. Default is 2.

    Returns
    -------
    np.ndarray
        Feature matrix of shape [T, D * (order + 1)].
    """
    if order <= 0:
        return mfcc.astype(np.float32)
    T, D = mfcc.shape
    N = 2
    denom = 2.0 * sum((k * k) for k in range(1, N + 1))

    def _delta(x: np.ndarray) -> np.ndarray:
        padded = np.concatenate([
            np.repeat(x[:1, :], N, axis=0),
            x,
            np.repeat(x[-1:, :], N, axis=0),
        ], axis=0)
        out = np.zeros_like(x, dtype=np.float32)
        for t in range(T):
            acc = np.zeros((D,), dtype=np.float32)
            for k in range(1, N + 1):
                acc += k * (padded[t + N + k, :] - padded[t + N - k, :])
            out[t, :] = acc / denom
        return out

    delta = _delta(mfcc)
    if order == 1:
        return np.concatenate([mfcc, delta], axis=1).astype(np.float32)
    deltadelta = _delta(delta)
    return np.concatenate([mfcc, delta, deltadelta], axis=1).astype(np.float32)


def _main():
    parser = argparse.ArgumentParser(description="Extract MFCC features from a WAV file")
    parser.add_argument("wav_path", type=str, help="Path to input WAV file")
    parser.add_argument("--target_sr", type=int, default=16000, help="Target sample rate (Hz)")
    parser.add_argument("--frame_length_ms", type=float, default=25.0, help="Frame length (ms)")
    parser.add_argument("--frame_shift_ms", type=float, default=10.0, help="Frame shift (ms)")
    parser.add_argument("--n_mels", type=int, default=40, help="Number of Mel filters")
    parser.add_argument("--n_mfcc", type=int, default=13, help="Number of MFCC coefficients")
    parser.add_argument("--pre_emphasis", type=float, default=0.97, help="Pre-emphasis coefficient")
    parser.add_argument("--append_deltas", type=int, default=0, help="0: none, 1: Δ, 2: Δ+ΔΔ")
    parser.add_argument("--plot", action="store_true", help="Plot MFCCs and save to PNG")
    parser.add_argument("--out_png", type=str, default="mfcc.png", help="Output PNG path if --plot")
    args = parser.parse_args()

    waveform, sr = load_wav(args.wav_path, target_sr=args.target_sr)
    mfcc = compute_mfcc(
        waveform,
        sr,
        frame_length_ms=args.frame_length_ms,
        frame_shift_ms=args.frame_shift_ms,
        n_mels=args.n_mels,
        n_mfcc=args.n_mfcc,
        pre_emphasis=args.pre_emphasis,
    )
    if args.append_deltas > 0:
        mfcc = append_deltas(mfcc, order=args.append_deltas)
    print(f"MFCC shape: {mfcc.shape}")

    if args.plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.imshow(mfcc.T, origin="lower", aspect="auto", interpolation="nearest")
        plt.title("MFCC" if args.append_deltas == 0 else "MFCC with Deltas")
        plt.xlabel("Frame")
        plt.ylabel("Coefficient")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(args.out_png)
        print(f"Saved plot to {args.out_png}")


if __name__ == "__main__":
    _main()
