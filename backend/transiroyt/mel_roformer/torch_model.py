# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted to PyTorch from model.py in this directory; see LICENSE and UPSTREAM.md.
"""Kim checkpoint-compatible PyTorch inference for Windows CPU/CUDA.

Uses the same Slaney bands, complex stereo interleaving, RoPE, normalization
and mask averaging as the MIT MLX model. Training and loss code are omitted.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from librosa.filters import mel
from torch import nn
from torch.nn import functional as F

from .config import MelRoFormerConfig


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.scale = math.sqrt(dim)

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.width = config.heads, config.dim_head
        self.norm = RMSNorm(config.dim)
        self.to_qkv = nn.Linear(config.dim, 3 * self.heads * self.width, bias=False)
        self.to_gates = nn.Linear(config.dim, self.heads)
        self.to_out = nn.Sequential(nn.Linear(self.heads * self.width, config.dim, bias=False))

    def forward(self, x):
        batch, length, _ = x.shape
        h = self.norm(x)
        q, k, v = self.to_qkv(h).reshape(batch, length, 3, self.heads, self.width).unbind(2)
        q, k, v = (value.transpose(1, 2) for value in (q, k, v))
        frequencies = 10000 ** (-torch.arange(0, self.width, 2, device=x.device).float() / self.width)
        angles = torch.arange(length, device=x.device).float()[:, None] * frequencies[None]
        cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        def rotate(value):
            even, odd = value[..., ::2], value[..., 1::2]
            return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)
        attended = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        attended = attended * self.to_gates(h).sigmoid().transpose(1, 2)[..., None]
        return self.to_out(attended.transpose(1, 2).reshape(batch, length, -1))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(config.dim), nn.Linear(config.dim, config.dim * config.ff_mult),
                                 nn.GELU(), nn.Identity(), nn.Linear(config.dim * config.ff_mult, config.dim))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(config), FeedForward(config)])])
        self.norm = RMSNorm(config.dim)

    def forward(self, x):
        for attention, feedforward in self.layers:
            x = x + attention(x)
            x = x + feedforward(x)
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, config, dimensions):
        super().__init__()
        self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(dim), nn.Linear(dim, config.dim))
                                          for dim in dimensions])


class MaskEstimator(nn.Module):
    def __init__(self, config, dimensions):
        super().__init__()
        self.to_freqs = nn.ModuleList()
        for dim in dimensions:
            layers = [nn.Linear(config.dim, config.mlp_hidden), nn.Tanh()]
            for _ in range(config.mask_estimator_depth - 1):
                layers.extend([nn.Linear(config.mlp_hidden, config.mlp_hidden), nn.Tanh()])
            layers.extend([nn.Linear(config.mlp_hidden, dim * 2)])
            self.to_freqs.append(nn.Sequential(nn.Sequential(*layers), nn.GLU(dim=-1)))


class MelRoFormer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or MelRoFormerConfig()
        config = self.config
        bank = mel(sr=config.sample_rate, n_fft=config.n_fft, n_mels=config.num_bands)
        bank[0, 0], bank[-1, -1] = 1, 1
        indices = [np.array([2 * value + channel for value in np.flatnonzero(band > 0)
                             for channel in range(2)], dtype=np.int64) for band in bank]
        self.band_indices = []
        for index, values in enumerate(indices):
            name = f"indices_{index}"
            self.register_buffer(name, torch.from_numpy(values), persistent=False)
            self.band_indices.append(name)
        counts = np.bincount(np.concatenate(indices), minlength=config.freq_bins * 2)
        self.register_buffer("counts", torch.tensor(counts, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(config.n_fft), persistent=False)
        dimensions = [len(values) * 2 for values in indices]
        self.band_split = BandSplit(config, dimensions)
        self.layers = nn.ModuleList([nn.ModuleList([Transformer(config), Transformer(config)])
                                     for _ in range(config.depth)])
        self.mask_estimators = nn.ModuleList([MaskEstimator(config, dimensions)])

    def load_checkpoint(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # RoPE frequencies are computed from the sequence length; other weights
        # must all match, so a wrong architecture cannot silently produce audio.
        state = {key: value for key, value in state.items() if not key.endswith("rotary_embed.freqs")}
        self.load_state_dict(state, strict=True)
        return self

    def forward(self, audio):
        batch, channels, length = audio.shape
        config = self.config
        spectrum = torch.stft(audio.reshape(batch * channels, length), config.n_fft,
                               config.hop_length, window=self.window, return_complex=True)
        bins, frames = spectrum.shape[-2:]
        spectrum = spectrum.reshape(batch, channels, bins, frames).transpose(1, 2).reshape(batch, bins * channels, frames)
        representation = torch.view_as_real(spectrum)
        bands = []
        for name, projection in zip(self.band_indices, self.band_split.to_features, strict=True):
            selected = representation.index_select(1, getattr(self, name))
            bands.append(projection(selected.transpose(1, 2).reshape(batch, frames, -1)))
        x = torch.stack(bands, dim=2)
        count, dim = x.shape[-2:]
        for time_transformer, frequency_transformer in self.layers:
            x = time_transformer(x.transpose(1, 2).reshape(batch * count, frames, dim))
            x = x.reshape(batch, count, frames, dim).transpose(1, 2)
            x = frequency_transformer(x.reshape(batch * frames, count, dim)).reshape(batch, frames, count, dim)
        masks = torch.zeros_like(representation)
        for index, (name, projection) in enumerate(zip(self.band_indices, self.mask_estimators[0].to_freqs, strict=True)):
            ids = getattr(self, name)
            values = projection(x[:, :, index]).reshape(batch, frames, len(ids), 2).transpose(1, 2)
            masks.index_add_(1, ids, values)
        masks = torch.view_as_complex((masks / self.counts[None, :, None, None]).contiguous())
        output = (spectrum * masks).reshape(batch, bins, channels, frames).transpose(1, 2)
        return torch.istft(output.reshape(batch * channels, bins, frames), config.n_fft,
                            config.hop_length, window=self.window, length=length).reshape(batch, channels, length)
