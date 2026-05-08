"""Command-line interface for audio source separation."""

from __future__ import annotations

from pathlib import Path

import click

from sound_source_separation.separator import OnnxSeparator


@click.command()
@click.argument("audio_path", type=click.Path(exists=True))
@click.option(
    "--model",
    "-m",
    required=True,
    type=click.Path(exists=True),
    help="Path to the ONNX model file.",
)
@click.option(
    "--output-dir",
    "-o",
    default="./stems",
    type=click.Path(),
    help="Directory to write separated stems.",
)
@click.option(
    "--sample-rate",
    "-sr",
    default=44100,
    type=int,
    help="Audio sample rate.",
)
@click.option(
    "--n-fft",
    default=4096,
    type=int,
    help="FFT window size.",
)
@click.option(
    "--hop-length",
    default=1024,
    type=int,
    help="Hop length for STFT.",
)
@click.option(
    "--segment-length",
    default=256,
    type=int,
    help="STFT frames per inference chunk.",
)
def main(
    audio_path: str,
    model: str,
    output_dir: str,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    segment_length: int,
) -> None:
    """Separate AUDIO_PATH into multitrack stems using an ONNX model."""
    separator = OnnxSeparator(
        model_path=model,
        n_fft=n_fft,
        hop_length=hop_length,
        segment_length=segment_length,
    )

    click.echo(f"Separating: {audio_path}")
    click.echo(f"Model:      {model}")
    click.echo(f"Output:     {output_dir}")
    click.echo(f"FFT size:   {n_fft}  |  Hop: {hop_length}  |  SR: {sample_rate}")
    click.echo()

    paths = separator.separate_to_files(
        audio_path=audio_path,
        output_dir=output_dir,
        sample_rate=sample_rate,
    )

    for stem_name, stem_path in paths.items():
        click.echo(f"  ✓ {stem_name:>8s} → {stem_path}")

    click.echo()
    click.echo(f"Done — {len(paths)} stems written to {Path(output_dir).resolve()}")


if __name__ == "__main__":
    main()
