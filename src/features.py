"""Hand-built acoustic features: MFCCs (+ deltas), pitch, energy, spectral shape.

I implemented the MFCC pipeline directly with NumPy/SciPy instead of pulling
in librosa: the steps are standard (pre-emphasis, framing, mel filterbank,
log, DCT) and keeping them visible makes the feature design easy to inspect
and reproduce with a small dependency list.

Each utterance is summarised by the mean and standard deviation of every
frame-level feature, giving one fixed-length vector per recording.
"""
from __future__ import annotations

import numpy as np
from scipy.io import wavfile
from scipy.signal import decimate, get_window
from scipy.fftpack import dct

TARGET_SR = 16_000          # RAVDESS audio is 48 kHz; decimate by 3
FRAME_LEN = int(0.025 * TARGET_SR)   # 25 ms
FRAME_STEP = int(0.010 * TARGET_SR)  # 10 ms
N_FFT = 512
N_MEL = 26
N_MFCC = 13
FMIN, FMAX = 50.0, 8_000.0


def load_audio(path) -> np.ndarray:
    """Load a .wav as mono float32 at 16 kHz, peak-normalised, silence-trimmed."""
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float64)
    if sr != TARGET_SR:
        if sr % TARGET_SR != 0:
            raise ValueError(f"Unsupported sample rate {sr} for {path}")
        data = decimate(data, sr // TARGET_SR, ftype="fir")
    # Trim leading/trailing near-silence (RAVDESS clips are padded).
    energy = np.abs(data)
    above = np.flatnonzero(energy > 0.02 * energy.max())
    if len(above):
        pad = int(0.05 * TARGET_SR)
        data = data[max(0, above[0] - pad): above[-1] + pad + 1]
    peak = np.abs(data).max()
    return (data / peak if peak > 0 else data).astype(np.float64)


def _frame(signal: np.ndarray) -> np.ndarray:
    if len(signal) < FRAME_LEN:
        signal = np.pad(signal, (0, FRAME_LEN - len(signal)))
    n_frames = 1 + (len(signal) - FRAME_LEN) // FRAME_STEP
    idx = np.arange(FRAME_LEN)[None, :] + FRAME_STEP * np.arange(n_frames)[:, None]
    return signal[idx]


def _mel_filterbank() -> np.ndarray:
    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    def mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    points = mel_to_hz(np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MEL + 2))
    bins = np.floor((N_FFT + 1) * points / TARGET_SR).astype(int)
    fb = np.zeros((N_MEL, N_FFT // 2 + 1))
    for m in range(1, N_MEL + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, centre):
            fb[m - 1, k] = (k - left) / max(centre - left, 1)
        for k in range(centre, right):
            fb[m - 1, k] = (right - k) / max(right - centre, 1)
    return fb


_MEL_FB = _mel_filterbank()


def _deltas(feats: np.ndarray, width: int = 2) -> np.ndarray:
    """Regression delta over +/- ``width`` frames (standard HTK formula)."""
    padded = np.pad(feats, ((width, width), (0, 0)), mode="edge")
    denom = 2 * sum(i * i for i in range(1, width + 1))
    out = np.zeros_like(feats)
    for i in range(1, width + 1):
        out += i * (padded[width + i: width + i + len(feats)]
                    - padded[width - i: width - i + len(feats)])
    return out / denom


def _f0_track(frames: np.ndarray) -> np.ndarray:
    """Crude autocorrelation pitch (Hz) per frame; 0 where unvoiced/weak.

    Search range 60-400 Hz covers the actors' speaking pitch. Only summary
    statistics of voiced frames are used, so occasional octave errors are
    tolerable -- this is a prosody cue, not a pitch tracker.
    """
    min_lag, max_lag = TARGET_SR // 400, TARGET_SR // 60
    f0 = np.zeros(len(frames))
    for i, frame in enumerate(frames):
        frame = frame - frame.mean()
        corr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
        if corr[0] <= 0:
            continue
        segment = corr[min_lag:max_lag]
        lag = int(np.argmax(segment)) + min_lag
        if corr[lag] / corr[0] > 0.3:  # voiced enough to trust
            f0[i] = TARGET_SR / lag
    return f0


def frame_features(signal: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Frame-level feature matrix (n_frames, n_features) and feature names."""
    emphasised = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    frames = _frame(emphasised) * get_window("hamming", FRAME_LEN)
    spectrum = np.fft.rfft(frames, n=N_FFT)
    power = (np.abs(spectrum) ** 2) / N_FFT

    mel_energy = np.maximum(power @ _MEL_FB.T, 1e-10)
    mfcc = dct(np.log(mel_energy), type=2, axis=1, norm="ortho")[:, :N_MFCC]
    mfcc_d1 = _deltas(mfcc)
    mfcc_d2 = _deltas(mfcc_d1)

    freqs = np.fft.rfftfreq(N_FFT, 1 / TARGET_SR)
    magnitude = np.abs(spectrum)
    total = magnitude.sum(axis=1) + 1e-10
    centroid = (magnitude @ freqs) / total
    bandwidth = np.sqrt(np.maximum((magnitude @ (freqs ** 2)) / total - centroid ** 2, 0.0))
    cumulative = np.cumsum(magnitude, axis=1) / total[:, None]
    rolloff = freqs[np.argmax(cumulative >= 0.85, axis=1)]
    flatness = np.exp(np.log(power + 1e-10).mean(axis=1)) / (power.mean(axis=1) + 1e-10)

    raw_frames = _frame(signal)
    rms = np.sqrt((raw_frames ** 2).mean(axis=1))
    zcr = (np.abs(np.diff(np.sign(raw_frames), axis=1)) > 0).mean(axis=1)
    log_energy = np.log(rms ** 2 + 1e-10)

    f0 = _f0_track(raw_frames)

    blocks = [mfcc, mfcc_d1, mfcc_d2,
              np.column_stack([log_energy, centroid, bandwidth, rolloff,
                               flatness, zcr, f0])]
    names = ([f"mfcc{i}" for i in range(N_MFCC)]
             + [f"mfcc_d1_{i}" for i in range(N_MFCC)]
             + [f"mfcc_d2_{i}" for i in range(N_MFCC)]
             + ["log_energy", "centroid", "bandwidth", "rolloff",
                "flatness", "zcr", "f0"])
    return np.hstack(blocks), names


def utterance_vector(path) -> tuple[np.ndarray, list[str]]:
    """Mean, std and 10th/90th percentiles of every frame feature, plus duration and voiced fraction.

    F0 statistics are computed over voiced frames only (zeros excluded);
    if no frame is voiced they are 0.
    """
    signal = load_audio(path)
    feats, names = frame_features(signal)
    f0 = feats[:, -1]
    voiced = f0[f0 > 0]
    core = feats[:, :-1]
    summary = [core.mean(axis=0), core.std(axis=0),
               np.percentile(core, 10, axis=0), np.percentile(core, 90, axis=0)]
    summary_names = ([f"{n}_mean" for n in names[:-1]]
                     + [f"{n}_std" for n in names[:-1]]
                     + [f"{n}_p10" for n in names[:-1]]
                     + [f"{n}_p90" for n in names[:-1]])
    extra = np.array([
        voiced.mean() if len(voiced) else 0.0,
        voiced.std() if len(voiced) else 0.0,
        np.percentile(voiced, 10) if len(voiced) else 0.0,
        np.percentile(voiced, 90) if len(voiced) else 0.0,
        len(voiced) / max(len(f0), 1),
        len(signal) / TARGET_SR,
    ])
    extra_names = ["f0_mean", "f0_std", "f0_p10", "f0_p90",
                   "voiced_fraction", "duration_s"]
    return np.concatenate(summary + [extra]), summary_names + extra_names
