"""Audio I/O and STFT/ISTFT preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(
    path: str | Path,
    sample_rate: int = 44100,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file and return samples + sample rate.

    Parameters
    ----------
    path:
        Path to the audio file (WAV, FLAC, OGG, etc.).
    sample_rate:
        Target sample rate.  If the file has a different rate the caller
        should resample externally (librosa).
    mono:
        If ``True`` downmix to mono.

    Returns
    -------
    audio:
        1-D float32 array of shape ``(num_samples,)`` when *mono* is True,
        else 2-D ``(num_samples, channels)``.
    sr:
        Actual sample rate of the file.
    """
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if mono and audio.ndim == 2 and audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    elif mono and audio.ndim == 2 and audio.shape[1] == 1:
        audio = audio[:, 0]
    return audio, sr


def save_audio(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 44100,
) -> None:
    """Write a numpy array to a WAV file."""
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def stft(
    audio: np.ndarray,
    n_fft: int = 4096,
    hop_length: int = 1024,
    window: str = "hann",
) -> np.ndarray:
    """Compute the Short-Time Fourier Transform.

    Parameters
    ----------
    audio:
        1-D float32 time-domain signal.
    n_fft:
        FFT window size.
    hop_length:
        Hop between successive frames.
    window:
        Window function name (``"hann"``).

    Returns
    -------
    Complex spectrogram of shape ``(n_fft // 2 + 1, num_frames)``.
    """
    if window == "hann":
        win = np.hanning(n_fft).astype(np.float32)
    else:
        win = np.ones(n_fft, dtype=np.float32)

    # Pad signal so that frames are centred
    pad_len = n_fft // 2
    audio_padded = np.pad(audio, (pad_len, pad_len), mode="reflect")

    num_frames = 1 + (len(audio_padded) - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        audio_padded,
        shape=(num_frames, n_fft),
        strides=(audio_padded.strides[0] * hop_length, audio_padded.strides[0]),
    ).copy()

    frames *= win
    spec = np.fft.rfft(frames, n=n_fft, axis=1).T  # (freq_bins, time_frames)
    return spec.astype(np.complex64)


def istft(
    spec: np.ndarray,
    n_fft: int = 4096,
    hop_length: int = 1024,
    length: int | None = None,
) -> np.ndarray:
    """Inverse STFT using overlap-add.

    Parameters
    ----------
    spec:
        Complex spectrogram ``(n_fft // 2 + 1, num_frames)``.
    n_fft:
        FFT window size (must match the forward STFT).
    hop_length:
        Hop length (must match the forward STFT).
    length:
        Desired output length.  If given the result is cropped / padded.

    Returns
    -------
    Reconstructed time-domain signal (float32).
    """
    win = np.hanning(n_fft).astype(np.float32)
    spec_t = spec.T  # (time_frames, freq_bins)
    num_frames = spec_t.shape[0]
    expected_len = n_fft + hop_length * (num_frames - 1)

    output = np.zeros(expected_len, dtype=np.float32)
    window_sum = np.zeros(expected_len, dtype=np.float32)

    for i in range(num_frames):
        frame = np.fft.irfft(spec_t[i], n=n_fft).astype(np.float32)
        start = i * hop_length
        output[start : start + n_fft] += frame * win
        window_sum[start : start + n_fft] += win ** 2

    # Normalise by the window overlap
    nonzero = window_sum > 1e-8
    output[nonzero] /= window_sum[nonzero]

    # Remove padding that was added during forward STFT
    pad_len = n_fft // 2
    output = output[pad_len:]

    if length is not None:
        if len(output) > length:
            output = output[:length]
        elif len(output) < length:
            output = np.pad(output, (0, length - len(output)))

    return output


def magnitude(spec: np.ndarray) -> np.ndarray:
    """Compute magnitude from a complex spectrogram."""
    return np.abs(spec).astype(np.float32)


def phase(spec: np.ndarray) -> np.ndarray:
    """Compute phase angle from a complex spectrogram."""
    return np.angle(spec).astype(np.float32)


def apply_mask(
    mask: np.ndarray,
    complex_spec: np.ndarray,
) -> np.ndarray:
    """Apply a real-valued soft mask to a complex spectrogram.

    Parameters
    ----------
    mask:
        Soft mask ``(F, T)`` with values in [0, 1].
    complex_spec:
        Complex spectrogram ``(F, T)``.

    Returns
    -------
    Masked complex spectrogram ``(F, T)``.
    """
    return (mask * complex_spec).astype(np.complex64)
