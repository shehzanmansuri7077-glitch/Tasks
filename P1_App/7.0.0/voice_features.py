"""Pure NumPy/SciPy acoustic feature extractor for P1 Task 3 (Voice Age & Emotion)."""
from __future__ import annotations

import io
import wave
import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly, stft

TARGET_SR = 16000
N_MFCC = 20
N_MELS = 40
N_FFT = 512
WIN_LEN = 400   # 25 ms
HOP_LEN = 160   # 10 ms


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int = TARGET_SR, n_fft: int = N_FFT, n_mels: int = N_MELS,
                    fmin: float = 60.0, fmax: float = 7600.0) -> np.ndarray:
    mels = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


_MEL_FB = _mel_filterbank()
_FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / TARGET_SR).astype(np.float32)


def decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes (8/16/32-bit or IEEE float if standard PCM) to mono float32."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


def prepare_audio(samples: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 16 kHz, remove DC, trim silence, and gently normalize."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("Empty audio input.")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - float(np.mean(x))
    if sr != TARGET_SR:
        g = int(np.gcd(sr, TARGET_SR))
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        raise ValueError("Audio is silent. Please record or upload audible speech.")
    # Trim leading/trailing silence using 20 ms RMS windows
    hop = 320
    n_frames = max(1, len(x) // hop)
    rms = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) for i in range(n_frames)])
    thresh = max(0.01 * peak, 0.002)
    active = np.where(rms >= thresh)[0]
    if active.size > 0:
        start = max(0, (active[0] - 2) * hop)
        end = min(len(x), (active[-1] + 3) * hop)
        x = x[start:end]
    # Limit to max 15 seconds for predictable runtime
    if len(x) > TARGET_SR * 15:
        x = x[:TARGET_SR * 15]
    if len(x) < int(0.35 * TARGET_SR):
        raise ValueError("Voice note too short (need at least 0.35 s of speech).")
    rms_val = float(np.sqrt(np.mean(x ** 2)))
    if rms_val > 1e-6:
        x = np.clip(x * (0.1 / rms_val), -1.0, 1.0)
    return x.astype(np.float32)


def extract_features(samples: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Extract a 76-dim acoustic feature vector (pitch, MFCCs, deltas, spectral, voice quality)."""
    x = prepare_audio(samples, sr)
    # Pre-emphasis for spectral & MFCC clarity
    emph = np.append(x[0], x[1:] - 0.97 * x[:-1])

    # Frame-level RMS & ZCR on raw prepared audio
    n_frames = 1 + max(0, (len(x) - WIN_LEN) // HOP_LEN)
    idx = np.arange(WIN_LEN)[None, :] + HOP_LEN * np.arange(n_frames)[:, None]
    frames = x[idx]
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active_mask = frame_rms >= max(0.12 * float(np.median(frame_rms)), 0.005)
    if active_mask.sum() < 5:
        active_mask = np.ones_like(frame_rms, dtype=bool)

    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    active_rms = frame_rms[active_mask]
    rms_cv = float(np.std(active_rms) / (np.mean(active_rms) + 1e-8))
    rms_db = 20.0 * np.log10(active_rms + 1e-6)
    rms_dyn = float(np.percentile(rms_db, 90) - np.percentile(rms_db, 10))
    shimmer = float(np.mean(np.abs(np.diff(active_rms))) / (np.mean(active_rms) + 1e-8)) if len(active_rms) > 2 else 0.0

    # Pitch (F0) via vectorized FFT normalized autocorrelation on 40 ms windows
    p_win = 640
    p_hop = 160
    min_lag = TARGET_SR // 340  # 47 (~340 Hz)
    max_lag = TARGET_SR // 60   # 266 (~60 Hz)
    f0_vals = []
    if len(x) >= p_win:
        p_frames = 1 + (len(x) - p_win) // p_hop
        p_idx = np.arange(p_win)[None, :] + p_hop * np.arange(p_frames)[:, None]
        segs = x[p_idx]
        p_energy = np.mean(segs ** 2, axis=1)
        e_thresh = max(0.15 * float(np.median(p_energy)), 1e-5)
        keep = p_energy >= e_thresh
        if np.any(keep):
            hann = np.hanning(p_win).astype(np.float32)
            v_segs = segs[keep] * hann[None, :]
            v_segs = v_segs - np.mean(v_segs, axis=1, keepdims=True)
            denom = np.sum(v_segs ** 2, axis=1)
            valid = denom >= 1e-8
            if np.any(valid):
                v_segs = v_segs[valid]
                denom = denom[valid]
                spec = np.fft.rfft(v_segs, n=2 * p_win, axis=1)
                ac = np.fft.irfft(spec * np.conj(spec), n=2 * p_win, axis=1)[:, :p_win]
                ac = ac / denom[:, None]
                seg_ac = ac[:, min_lag:max_lag + 1]
                best_idxs = np.argmax(seg_ac, axis=1)
                peaks = seg_ac[np.arange(len(best_idxs)), best_idxs]
                for row_i, (bi, pk) in enumerate(zip(best_idxs, peaks)):
                    if pk >= 0.42:
                        lag = float(min_lag + bi)
                        if 0 < bi < seg_ac.shape[1] - 1:
                            y0, y1, y2 = seg_ac[row_i, bi - 1], seg_ac[row_i, bi], seg_ac[row_i, bi + 1]
                            d = (y0 - y2) / (2.0 * (y0 - 2.0 * y1 + y2) + 1e-9)
                            lag += float(np.clip(d, -0.5, 0.5))
                        f0_vals.append(TARGET_SR / lag)
    voiced_ratio = float(len(f0_vals) / max(1, (len(x) - p_win) // p_hop + 1))
    if len(f0_vals) >= 3:
        f0_arr = np.asarray(f0_vals, dtype=np.float32)
        f0_mean = float(np.mean(f0_arr))
        f0_std = float(np.std(f0_arr))
        f0_med = float(np.median(f0_arr))
        f0_p10, f0_p25, f0_p75, f0_p90 = [float(v) for v in np.percentile(f0_arr, [10, 25, 75, 90])]
        jitter = float(np.mean(np.abs(np.diff(f0_arr))) / (f0_mean + 1e-6))
    else:
        f0_mean = f0_med = f0_p10 = f0_p25 = f0_p75 = f0_p90 = 140.0
        f0_std = 0.0
        jitter = 0.0

    # STFT & Spectral features on active frames
    _, _, Z = stft(emph, fs=TARGET_SR, window="hann", nperseg=WIN_LEN, noverlap=WIN_LEN - HOP_LEN, nfft=N_FFT, boundary=None)
    mag = np.abs(Z).T  # (T, F)
    T = min(len(active_mask), mag.shape[0])
    mag = mag[:T][active_mask[:T]]
    if mag.shape[0] < 2:
        mag = np.abs(Z).T
    power = mag ** 2

    mag_sum = np.sum(mag, axis=1, keepdims=True) + 1e-9
    centroid = np.sum(mag * _FREQS[None, :], axis=1) / mag_sum[:, 0]
    bandwidth = np.sqrt(np.sum(mag * ((_FREQS[None, :] - centroid[:, None]) ** 2), axis=1) / mag_sum[:, 0])
    cumsum_p = np.cumsum(power, axis=1)
    total_p = cumsum_p[:, -1:] + 1e-9
    rolloff_idx = np.argmax(cumsum_p >= 0.85 * total_p, axis=1)
    rolloff = _FREQS[rolloff_idx]
    geo_mean = np.exp(np.mean(np.log(power + 1e-10), axis=1))
    arith_mean = np.mean(power, axis=1) + 1e-10
    flatness = geo_mean / arith_mean

    low_e = np.sum(power[:, (_FREQS >= 60) & (_FREQS < 500)], axis=1)
    mid_e = np.sum(power[:, (_FREQS >= 500) & (_FREQS < 4000)], axis=1) + 1e-9
    low_high_ratio = np.log1p(low_e / mid_e)

    # MFCCs + Deltas
    mel_spec = np.dot(power, _MEL_FB.T)
    log_mel = np.log(mel_spec + 1e-6)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)
    if mfcc.shape[0] >= 3:
        delta = np.diff(mfcc[:, :13], axis=0)
        delta_abs_mean = np.mean(np.abs(delta), axis=0)
    else:
        delta_abs_mean = np.zeros(13, dtype=np.float32)

    feat = np.concatenate([
        np.array([
            f0_mean, f0_std, f0_med, f0_p10, f0_p25, f0_p75, f0_p90, voiced_ratio, jitter,
            float(np.mean(centroid)), float(np.std(centroid)),
            float(np.mean(bandwidth)), float(np.std(bandwidth)),
            float(np.mean(rolloff)), float(np.std(rolloff)),
            float(np.mean(flatness)), float(np.std(flatness)),
            float(np.mean(zcr[active_mask])), float(np.std(zcr[active_mask])),
            rms_cv, rms_dyn, shimmer,
            float(np.mean(low_high_ratio)),
        ], dtype=np.float32),
        mfcc_mean.astype(np.float32),
        mfcc_std.astype(np.float32),
        delta_abs_mean.astype(np.float32),
    ])
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
