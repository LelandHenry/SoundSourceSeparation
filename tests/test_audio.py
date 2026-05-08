"""Tests for audio I/O and STFT utilities."""

import tempfile
from pathlib import Path

import numpy as np

from sound_source_separation.audio import (
    apply_mask,
    istft,
    load_audio,
    magnitude,
    phase,
    save_audio,
    stft,
)


class TestAudioIO:
    def test_save_and_load_mono(self):
        sr = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
        signal = 0.5 * np.sin(2 * np.pi * 440 * t)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = Path(f.name)

        save_audio(path, signal, sample_rate=sr)
        loaded, loaded_sr = load_audio(path, sample_rate=sr, mono=True)

        assert loaded_sr == sr
        assert loaded.ndim == 1
        # PCM_16 quantisation introduces small errors
        np.testing.assert_allclose(loaded, signal, atol=2e-4)
        path.unlink()

    def test_save_and_load_stereo(self):
        sr = 22050
        n = sr  # 1 second
        stereo = np.random.randn(n, 2).astype(np.float32) * 0.1

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = Path(f.name)

        save_audio(path, stereo, sample_rate=sr)
        loaded, _ = load_audio(path, mono=False)

        assert loaded.ndim == 2
        assert loaded.shape[1] == 2
        path.unlink()


class TestSTFT:
    def test_stft_shape(self):
        n_fft = 1024
        hop = 256
        signal = np.random.randn(44100).astype(np.float32)
        spec = stft(signal, n_fft=n_fft, hop_length=hop)
        assert spec.shape[0] == n_fft // 2 + 1
        assert spec.dtype == np.complex64

    def test_roundtrip(self):
        n_fft = 1024
        hop = 256
        signal = np.random.randn(22050).astype(np.float32)
        spec = stft(signal, n_fft=n_fft, hop_length=hop)
        reconstructed = istft(spec, n_fft=n_fft, hop_length=hop, length=len(signal))
        np.testing.assert_allclose(reconstructed, signal, atol=1e-3)

    def test_istft_length(self):
        n_fft = 2048
        hop = 512
        length = 16000
        signal = np.random.randn(length).astype(np.float32)
        spec = stft(signal, n_fft=n_fft, hop_length=hop)
        recon = istft(spec, n_fft=n_fft, hop_length=hop, length=length)
        assert len(recon) == length


class TestMaskOperations:
    def test_magnitude(self):
        spec = np.array([[1 + 2j, 3 + 4j]], dtype=np.complex64)
        mag = magnitude(spec)
        expected = np.abs(spec).astype(np.float32)
        np.testing.assert_allclose(mag, expected)

    def test_phase(self):
        spec = np.array([[1 + 2j, 3 + 4j]], dtype=np.complex64)
        ph = phase(spec)
        expected = np.angle(spec).astype(np.float32)
        np.testing.assert_allclose(ph, expected)

    def test_apply_mask(self):
        spec = np.ones((3, 4), dtype=np.complex64) * (1 + 1j)
        mask = np.full((3, 4), 0.5, dtype=np.float32)
        result = apply_mask(mask, spec)
        expected = spec * 0.5
        np.testing.assert_allclose(result, expected)
        assert result.dtype == np.complex64
