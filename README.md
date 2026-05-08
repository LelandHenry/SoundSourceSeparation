# Sound Source Separation

An audio segmentation model that utilizes ONNX to separate multitrack audio samples into individual stems.

## Overview

This project implements a U-Net-based deep learning model for audio source separation. The model operates in the frequency domain (STFT) and uses learned spectral masks to isolate individual sources from a mixed audio signal.

### Supported Stems

The model separates audio into **4 stems**:
- **Vocals** — singing, speech, and other vocal content
- **Drums** — percussive elements
- **Bass** — bass guitar, synth bass, and low-frequency instruments
- **Other** — remaining instruments (guitar, keys, synths, etc.)

## Architecture

```
Input Audio (WAV)
    │
    ▼
┌──────────────┐
│  STFT        │  Short-Time Fourier Transform
│  Preprocessing│  → Magnitude spectrogram
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  U-Net Model │  Encoder-decoder with skip connections
│  (ONNX)      │  → Predicts N soft masks (one per stem)
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Mask Apply  │  Element-wise multiply: mask × spectrogram
│  + ISTFT     │  Inverse STFT → time-domain audio
└──────┬───────┘
       │
       ▼
Output Stems (WAV files)
```

## Installation

```bash
# Clone the repository
git clone https://github.com/LelandHenry/SoundSourceSeparation.git
cd SoundSourceSeparation

# Install with pip
pip install -e ".[dev]"
```

## Usage

### Export a Model to ONNX

```bash
# Export a randomly initialized model (for testing the pipeline)
python -m sound_source_separation.export_onnx --output model.onnx

# Export with custom parameters
python -m sound_source_separation.export_onnx \
    --output model.onnx \
    --n-fft 4096 \
    --num-stems 4
```

### Separate Audio

```bash
# Separate a mixed audio file into stems
sound-separate input_mix.wav --model model.onnx --output-dir ./stems

# Specify stems and sample rate
sound-separate input_mix.wav \
    --model model.onnx \
    --output-dir ./stems \
    --sample-rate 44100 \
    --n-fft 4096
```

### Python API

```python
from sound_source_separation.separator import OnnxSeparator

separator = OnnxSeparator("model.onnx", n_fft=4096, hop_length=1024)
stems = separator.separate("input_mix.wav")

# stems is a dict: {"vocals": np.ndarray, "drums": np.ndarray, ...}
for name, audio in stems.items():
    separator.save_stem(audio, f"output_{name}.wav", sample_rate=44100)
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check src/ tests/
```

## How It Works

1. **STFT Preprocessing**: The input audio waveform is converted to a magnitude spectrogram using the Short-Time Fourier Transform. This provides a time-frequency representation that the neural network can process.

2. **U-Net Inference**: A U-Net encoder-decoder architecture processes the spectrogram. The encoder progressively downsamples to capture high-level features, while the decoder upsamples and uses skip connections to preserve fine-grained detail. The output is a set of soft masks (one per stem), each with values in [0, 1].

3. **Mask Application**: Each mask is multiplied element-wise with the original complex spectrogram to isolate the corresponding source.

4. **ISTFT Reconstruction**: The masked spectrograms are converted back to time-domain audio using the Inverse STFT, producing the final separated stems.

## License

MIT
