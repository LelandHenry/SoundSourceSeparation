"""ONNX inference engine for multitrack audio source separation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from sound_source_separation import STEM_NAMES
from sound_source_separation.audio import (
    apply_mask,
    istft,
    load_audio,
    magnitude,
    save_audio,
    stft,
)


class OnnxSeparator:
    """Run source separation using an ONNX model.

    Parameters
    ----------
    model_path:
        Path to the exported ``.onnx`` model file.
    n_fft:
        FFT size (must match the value used during export).
    hop_length:
        Hop length for the STFT.
    stem_names:
        Ordered stem names corresponding to the model's output channels.
    segment_length:
        Number of STFT time frames per inference chunk.  Longer audio is
        processed in overlapping segments and cross-faded.
    overlap:
        Overlap (in frames) between adjacent segments for cross-fading.
    providers:
        ONNX Runtime execution providers.
    """

    def __init__(
        self,
        model_path: str | Path,
        n_fft: int = 4096,
        hop_length: int = 1024,
        stem_names: tuple[str, ...] = STEM_NAMES,
        segment_length: int = 256,
        overlap: int = 16,
        providers: list[str] | None = None,
    ) -> None:
        if providers is None:
            providers = ["CPUExecutionProvider"]

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.stem_names = stem_names
        self.segment_length = segment_length
        self.overlap = overlap

        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self._input_name = self.session.get_inputs()[0].name
        self._output_name = self.session.get_outputs()[0].name

    def _pad_spectrogram(
        self, mag: np.ndarray, target_frames: int
    ) -> np.ndarray:
        """Zero-pad spectrogram along the time axis to *target_frames*."""
        freq_bins, time_frames = mag.shape
        if time_frames >= target_frames:
            return mag
        pad_width = ((0, 0), (0, target_frames - time_frames))
        return np.pad(mag, pad_width, mode="constant", constant_values=0)

    def _run_segment(self, mag_segment: np.ndarray) -> np.ndarray:
        """Run ONNX inference on a single spectrogram segment.

        Parameters
        ----------
        mag_segment:
            Magnitude spectrogram ``(F, T)`` for one segment.

        Returns
        -------
        Masks ``(num_stems, F, T)``.
        """
        inp = mag_segment[np.newaxis, np.newaxis, :, :]  # (1, 1, F, T)
        masks = self.session.run(
            [self._output_name], {self._input_name: inp.astype(np.float32)}
        )[0]
        return masks[0]  # (num_stems, F, T)

    def _separate_spectrogram(
        self, mag: np.ndarray
    ) -> np.ndarray:
        """Separate a full-length magnitude spectrogram into per-stem masks.

        Handles chunking with overlap and linear cross-fade.

        Returns
        -------
        Masks ``(num_stems, F, T_original)``.
        """
        freq_bins, total_frames = mag.shape
        seg = self.segment_length
        ovlp = self.overlap
        step = seg - ovlp

        if total_frames <= seg:
            padded = self._pad_spectrogram(mag, seg)
            masks = self._run_segment(padded)
            return masks[:, :, :total_frames]

        num_stems = len(self.stem_names)
        result = np.zeros((num_stems, freq_bins, total_frames), dtype=np.float32)
        weight = np.zeros((1, 1, total_frames), dtype=np.float32)

        start = 0
        while start < total_frames:
            end = min(start + seg, total_frames)
            chunk = mag[:, start:end]
            padded = self._pad_spectrogram(chunk, seg)
            seg_masks = self._run_segment(padded)
            actual_len = end - start

            # Build a linear ramp for cross-fading in overlap regions
            ramp = np.ones(actual_len, dtype=np.float32)
            if start > 0 and ovlp > 0:
                fade_len = min(ovlp, actual_len)
                ramp[:fade_len] = np.linspace(0, 1, fade_len, dtype=np.float32)
            if end < total_frames and ovlp > 0:
                fade_len = min(ovlp, actual_len)
                ramp[-fade_len:] = np.linspace(1, 0, fade_len, dtype=np.float32)

            ramp_3d = ramp[np.newaxis, np.newaxis, :]
            result[:, :, start:end] += seg_masks[:, :, :actual_len] * ramp_3d
            weight[:, :, start:end] += ramp_3d
            start += step

        # Normalise by accumulated weight
        weight_2d = weight[0, 0, :]  # (T,)
        nonzero = weight_2d > 1e-8
        result[:, :, nonzero] /= weight_2d[np.newaxis, np.newaxis, nonzero]

        return result

    def separate(
        self,
        audio_path: str | Path,
        sample_rate: int = 44100,
    ) -> dict[str, np.ndarray]:
        """Separate an audio file into stems.

        Parameters
        ----------
        audio_path:
            Path to the input audio file.
        sample_rate:
            Expected sample rate.

        Returns
        -------
        Dictionary mapping stem names to 1-D float32 numpy arrays.
        """
        audio, _sr = load_audio(audio_path, sample_rate=sample_rate, mono=True)
        original_length = len(audio)

        complex_spec = stft(audio, n_fft=self.n_fft, hop_length=self.hop_length)
        mag = magnitude(complex_spec)

        masks = self._separate_spectrogram(mag)

        stems: dict[str, np.ndarray] = {}
        for i, name in enumerate(self.stem_names):
            masked_spec = apply_mask(masks[i], complex_spec)
            stem_audio = istft(
                masked_spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                length=original_length,
            )
            stems[name] = stem_audio

        return stems

    def separate_to_files(
        self,
        audio_path: str | Path,
        output_dir: str | Path,
        sample_rate: int = 44100,
    ) -> dict[str, Path]:
        """Separate audio and write each stem to a WAV file.

        Returns
        -------
        Dictionary mapping stem names to output file paths.
        """
        stems = self.separate(audio_path, sample_rate=sample_rate)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, Path] = {}
        for name, audio in stems.items():
            out_path = output_dir / f"{name}.wav"
            save_audio(out_path, audio, sample_rate=sample_rate)
            paths[name] = out_path

        return paths

    @staticmethod
    def save_stem(
        audio: np.ndarray,
        path: str | Path,
        sample_rate: int = 44100,
    ) -> None:
        """Convenience wrapper around :func:`save_audio`."""
        save_audio(path, audio, sample_rate=sample_rate)
