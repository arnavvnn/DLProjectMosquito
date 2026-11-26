"""Shared audio utilities: loading, band-limiting, windowing, in-band SNR mixing,
out-of-band replacement and channel colouring (the "view 2" perturbations).
"""
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt

SR_BAND = 8000      # every recording is band-limited to 8 kHz sampling (0 to 4 kHz content)
SR_MODEL = 16000    # AST input rate
WIN_S = 1.92        # HumBugDB window length
BAND = (250.0, 3000.0)  # protected wingbeat band (female f0 200-700 Hz plus harmonics)


def load_bandlimited(path, offset=0.0, duration=None, out_sr=SR_MODEL):
    """Load audio, resample to 8 kHz (removes >4 kHz content that only 44.1 kHz
    devices have), then upsample to the model rate."""
    y, sr = sf.read(path, dtype="float32", always_2d=False, start=int(offset * sf.info(path).samplerate),
                    frames=-1 if duration is None else int(duration * sf.info(path).samplerate))
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR_BAND:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_BAND, res_type="soxr_hq")
    if out_sr != SR_BAND:
        y = librosa.resample(y, orig_sr=SR_BAND, target_sr=out_sr, res_type="soxr_hq")
    return y.astype(np.float32)


def load_native(path, out_sr=SR_MODEL):
    """Load without band-limiting (keeps up to out_sr/2 = 8 kHz content). Used only
    for the shortcut ablation."""
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != out_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=out_sr, res_type="soxr_hq")
    return y.astype(np.float32)


def fix_length(y, n):
    if len(y) >= n:
        return y[:n]
    reps = int(np.ceil(n / max(len(y), 1)))
    return np.tile(y, reps)[:n]   # tile short clips (CD-MSC clips average ~0.8 s)


def band_energy(y, sr=SR_MODEL, band=BAND, n_fft=1024):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    m = (f >= band[0]) & (f <= band[1])
    return float(S[m].mean() + 1e-12), S, f


def mix_at_inband_snr(x, b, snr_db, sr=SR_MODEL, band=BAND):
    """Return x + g*b with g chosen so that the in-band SNR equals snr_db."""
    ex, _, _ = band_energy(x, sr, band)
    eb, _, _ = band_energy(b, sr, band)
    g = np.sqrt(ex / (eb * 10 ** (snr_db / 10.0)))
    out = x + g * b
    peak = np.abs(out).max()
    return (out / peak * 0.9 if peak > 1 else out).astype(np.float32)


def _bandpass(y, lo, hi, sr):
    sos = butter(6, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def out_of_band_replace(x, b, sr=SR_MODEL, rng=np.random):
    """Keep x inside a jittered wingbeat band, replace everything outside it with
    the out-of-band part of another background clip b."""
    lo = rng.uniform(200, 350)
    hi = rng.uniform(2500, 3500)
    inb = _bandpass(x, lo, hi, sr)
    outb = b - _bandpass(b, lo, hi, sr)
    g = np.std(x - inb) / (np.std(outb) + 1e-8)
    return (inb + g * outb).astype(np.float32)


def channel_colour(x, sr=SR_MODEL, rng=np.random, n_fft=1024):
    """Random microphone-like colouring: spectral tilt of +/-6 dB over 0-4 kHz and a
    random low shelf below 400 Hz, applied in the STFT domain."""
    X = librosa.stft(x, n_fft=n_fft, hop_length=n_fft // 4)
    f = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    tilt = rng.uniform(-6, 6) * np.clip(f / 4000.0, 0, 1)
    shelf = rng.uniform(-9, 6) * (f < 400)
    g = 10 ** ((tilt + shelf) / 20.0)
    y = librosa.istft(X * g[:, None], hop_length=n_fft // 4, length=len(x))
    return y.astype(np.float32)


def snr_weight(snr_db, a=0.4, s0=0.0):
    """w(s) = sigmoid(a (s - s0)): views where the tone is inaudible get ~0 weight."""
    return 1.0 / (1.0 + np.exp(-a * (np.asarray(snr_db) - s0)))
