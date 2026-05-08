"""Tests for the U-Net source separation model."""

import torch

from sound_source_separation.model import ConvBlock, Decoder, Encoder, SeparationUNet


class TestConvBlock:
    def test_output_shape(self):
        block = ConvBlock(1, 16)
        x = torch.randn(2, 1, 64, 32)
        out = block(x)
        assert out.shape == (2, 16, 64, 32)

    def test_different_channels(self):
        block = ConvBlock(16, 32)
        x = torch.randn(1, 16, 32, 16)
        out = block(x)
        assert out.shape == (1, 32, 32, 16)


class TestEncoder:
    def test_output_and_skips(self):
        enc = Encoder(1, [16, 32, 64])
        x = torch.randn(1, 1, 64, 64)
        out, skips = enc(x)
        assert len(skips) == 3
        # After 3 pooling layers: 64 / 8 = 8
        assert out.shape[1] == 64
        assert out.shape[2] == 8
        assert out.shape[3] == 8


class TestDecoder:
    def test_output_shape(self):
        features = [128, 64, 32, 16]
        dec = Decoder(features)
        x = torch.randn(1, 128, 8, 8)
        skips = [
            torch.randn(1, 64, 16, 16),
            torch.randn(1, 32, 32, 32),
            torch.randn(1, 16, 64, 64),
        ]
        out = dec(x, skips)
        assert out.shape == (1, 16, 64, 64)


class TestSeparationUNet:
    def test_default_output_shape(self):
        model = SeparationUNet(num_stems=4, in_channels=1)
        x = torch.randn(1, 1, 2049, 256)
        with torch.no_grad():
            masks = model(x)
        assert masks.shape == (1, 4, 2049, 256)

    def test_mask_range(self):
        model = SeparationUNet(num_stems=4, in_channels=1)
        x = torch.randn(1, 1, 2049, 128)
        with torch.no_grad():
            masks = model(x)
        assert masks.min() >= 0.0
        assert masks.max() <= 1.0

    def test_custom_stems(self):
        model = SeparationUNet(num_stems=2, in_channels=1)
        x = torch.randn(1, 1, 2049, 64)
        with torch.no_grad():
            masks = model(x)
        assert masks.shape[1] == 2

    def test_batch_size(self):
        model = SeparationUNet(num_stems=4, in_channels=1)
        x = torch.randn(3, 1, 513, 64)
        with torch.no_grad():
            masks = model(x)
        assert masks.shape[0] == 3
