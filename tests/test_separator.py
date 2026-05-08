"""Tests for the ONNX separator and export pipeline."""

import tempfile
from pathlib import Path

import numpy as np

from sound_source_separation.audio import save_audio
from sound_source_separation.export_onnx import export_model
from sound_source_separation.separator import OnnxSeparator


def _make_test_wav(sr: int = 44100, duration: float = 1.0) -> Path:
    """Create a temporary WAV file with a sine tone."""
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    signal = 0.3 * np.sin(2 * np.pi * 440 * t)
    path = Path(tempfile.mktemp(suffix=".wav"))
    save_audio(path, signal, sample_rate=sr)
    return path


class TestExportOnnx:
    def test_export_creates_file(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "model.onnx"
            result = export_model(out, num_stems=4, n_fft=1024)
            assert result.exists()
            assert result.stat().st_size > 0

    def test_export_custom_stems(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "model.onnx"
            export_model(out, num_stems=2, n_fft=1024)
            assert out.exists()


class TestOnnxSeparator:
    def test_separate_returns_all_stems(self):
        n_fft = 1024
        hop = 256
        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "model.onnx"
            export_model(model_path, num_stems=4, n_fft=n_fft)

            wav_path = _make_test_wav(sr=22050, duration=0.5)
            sep = OnnxSeparator(
                model_path, n_fft=n_fft, hop_length=hop, segment_length=64
            )
            stems = sep.separate(wav_path, sample_rate=22050)

            assert set(stems.keys()) == {"vocals", "drums", "bass", "other"}
            for name, audio in stems.items():
                assert audio.ndim == 1
                assert len(audio) > 0

            wav_path.unlink()

    def test_separate_to_files(self):
        n_fft = 1024
        hop = 256
        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "model.onnx"
            export_model(model_path, num_stems=4, n_fft=n_fft)

            wav_path = _make_test_wav(sr=22050, duration=0.5)
            out_dir = Path(d) / "stems"

            sep = OnnxSeparator(
                model_path, n_fft=n_fft, hop_length=hop, segment_length=64
            )
            paths = sep.separate_to_files(
                wav_path, output_dir=out_dir, sample_rate=22050
            )

            assert len(paths) == 4
            for name, p in paths.items():
                assert p.exists()
                assert p.stat().st_size > 0

            wav_path.unlink()

    def test_output_length_matches_input(self):
        n_fft = 1024
        hop = 256
        sr = 22050
        duration = 0.5
        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "model.onnx"
            export_model(model_path, num_stems=4, n_fft=n_fft)

            wav_path = _make_test_wav(sr=sr, duration=duration)
            sep = OnnxSeparator(
                model_path, n_fft=n_fft, hop_length=hop, segment_length=64
            )
            stems = sep.separate(wav_path, sample_rate=sr)

            expected_len = int(sr * duration)
            for audio in stems.values():
                assert len(audio) == expected_len

            wav_path.unlink()

    def test_long_audio_chunking(self):
        """Ensure audio longer than segment_length is handled correctly."""
        n_fft = 1024
        hop = 256
        sr = 22050
        with tempfile.TemporaryDirectory() as d:
            model_path = Path(d) / "model.onnx"
            export_model(model_path, num_stems=4, n_fft=n_fft)

            wav_path = _make_test_wav(sr=sr, duration=3.0)
            sep = OnnxSeparator(
                model_path,
                n_fft=n_fft,
                hop_length=hop,
                segment_length=64,
                overlap=8,
            )
            stems = sep.separate(wav_path, sample_rate=sr)

            for audio in stems.values():
                assert audio.ndim == 1
                assert not np.any(np.isnan(audio))

            wav_path.unlink()
