"""U-Net model for audio source separation.

The model operates on magnitude spectrograms and predicts soft masks
for each target stem. Skip connections preserve fine-grained spectral
detail across the encoder-decoder path.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two-layer convolution block with batch normalisation and LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    """Contracting path of the U-Net."""

    def __init__(self, in_ch: int, features: list[int]) -> None:
        super().__init__()
        self.blocks: nn.ModuleList = nn.ModuleList()
        self.pools: nn.ModuleList = nn.ModuleList()
        prev = in_ch
        for f in features:
            self.blocks.append(ConvBlock(prev, f))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev = f

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skips: list[torch.Tensor] = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        return x, skips


class Decoder(nn.Module):
    """Expanding path of the U-Net."""

    def __init__(self, features: list[int]) -> None:
        super().__init__()
        self.upconvs: nn.ModuleList = nn.ModuleList()
        self.blocks: nn.ModuleList = nn.ModuleList()
        for i in range(len(features) - 1):
            self.upconvs.append(
                nn.ConvTranspose2d(
                    features[i], features[i + 1], kernel_size=2, stride=2
                )
            )
            self.blocks.append(ConvBlock(features[i + 1] * 2, features[i + 1]))

    def forward(
        self, x: torch.Tensor, skips: list[torch.Tensor]
    ) -> torch.Tensor:
        for upconv, block, skip in zip(self.upconvs, self.blocks, skips):
            x = upconv(x)
            # Crop skip to match spatial dims after upsampling
            dh = skip.size(2) - x.size(2)
            dw = skip.size(3) - x.size(3)
            if dh > 0 or dw > 0:
                skip = skip[
                    :, :, dh // 2 : dh // 2 + x.size(2), dw // 2 : dw // 2 + x.size(3)
                ]
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        return x


class SeparationUNet(nn.Module):
    """U-Net that predicts *num_stems* soft masks from a magnitude spectrogram.

    Parameters
    ----------
    num_stems:
        Number of output stems (default 4: vocals, drums, bass, other).
    in_channels:
        Number of input channels (1 for mono magnitude spectrogram).
    features:
        Channel sizes for each encoder level.
    """

    def __init__(
        self,
        num_stems: int = 4,
        in_channels: int = 1,
        features: list[int] | None = None,
    ) -> None:
        super().__init__()
        if features is None:
            features = [16, 32, 64, 128]

        self.num_stems = num_stems
        self.encoder = Encoder(in_channels, features)
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)

        decoder_features = [features[-1] * 2] + features[::-1]
        self.decoder = Decoder(decoder_features)

        self.head = nn.Conv2d(features[0], num_stems, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Magnitude spectrogram of shape ``(B, 1, F, T)``.

        Returns
        -------
        Soft masks of shape ``(B, num_stems, F, T)`` with values in [0, 1].
        """
        x_enc, skips = self.encoder(x)
        x_bot = self.bottleneck(x_enc)
        x_dec = self.decoder(x_bot, skips[::-1])

        # Ensure decoder output matches input spatial dims
        if x_dec.size(2) != x.size(2) or x_dec.size(3) != x.size(3):
            x_dec = torch.nn.functional.interpolate(
                x_dec, size=(x.size(2), x.size(3)), mode="bilinear", align_corners=False
            )

        masks = torch.sigmoid(self.head(x_dec))
        return masks
