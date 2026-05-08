"""Export the SeparationUNet model to ONNX format.

Can be run as a script::

    python -m sound_source_separation.export_onnx --output model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sound_source_separation.model import SeparationUNet


def export_model(
    output_path: str | Path,
    num_stems: int = 4,
    n_fft: int = 4096,
    opset_version: int = 17,
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Export a SeparationUNet to ONNX.

    Parameters
    ----------
    output_path:
        Destination ``.onnx`` file path.
    num_stems:
        Number of stems the model separates.
    n_fft:
        FFT size — determines the frequency-bin dimension of the input.
    opset_version:
        ONNX opset version.
    checkpoint_path:
        Optional path to a PyTorch checkpoint (``.pt``).  When *None* the
        model is exported with randomly initialised weights (useful for
        pipeline testing).

    Returns
    -------
    Resolved path to the exported file.
    """
    freq_bins = n_fft // 2 + 1
    model = SeparationUNet(num_stems=num_stems, in_channels=1)

    if checkpoint_path is not None:
        state = torch.load(str(checkpoint_path), map_location="cpu")
        model.load_state_dict(state)

    model.eval()

    # Use a fixed number of time frames for the dummy input.
    # At inference the separator will chunk / pad to match.
    dummy_time_frames = 256
    dummy_input = torch.randn(1, 1, freq_bins, dummy_time_frames)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["spectrogram"],
        output_names=["masks"],
        dynamic_axes={
            "spectrogram": {0: "batch", 3: "time_frames"},
            "masks": {0: "batch", 3: "time_frames"},
        },
    )
    return output_path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export SeparationUNet to ONNX"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="model.onnx", help="Output path"
    )
    parser.add_argument("--num-stems", type=int, default=4)
    parser.add_argument("--n-fft", type=int, default=4096)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    path = export_model(
        output_path=args.output,
        num_stems=args.num_stems,
        n_fft=args.n_fft,
        opset_version=args.opset,
        checkpoint_path=args.checkpoint,
    )
    print(f"Model exported to {path}")


if __name__ == "__main__":
    main()
