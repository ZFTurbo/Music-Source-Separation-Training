"""
Cross-Attention Spectral Feature Compression (SFC-CA) front end and its symmetric decoder,
as described in Stem Fission (arXiv:2612.27694, Sec. 3.1), after Saijo & Bando (2026):

  encoder: a shared conv stem over the complex STFT, then B learnable band queries per frame
           cross-attend over all STFT bins with learnable, mel-initialised positional biases.
  decoder: every STFT bin (its stem feature) cross-attends over the B band tokens and predicts
           a complex mask per bin.

The exact SFC-CA layer formulas are not given in the Stem Fission paper; this is a faithful-in-spirit
implementation with the stated hyper-parameters (d_sfc=192, B=256, 8 heads, SwiGLU, ~7M params).

Parameters that are tables rather than weight matrices (positional biases, query and bin embeddings)
are stored flat (1-D) so MSST's Muon split (p.ndim >= 2 -> Muon) sends them to the AdamW branch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def mel_positional_bias(num_bands: int, n_freqs: int, sample_rate: int, floor: float = -10.0) -> torch.Tensor:
    """(num_bands, n_freqs) Gaussian locality bias in mel space: band q prefers bins near its
    mel-spaced centre. Width = max(band spacing, local bin spacing) so no band is empty at low
    frequencies, where mel bands are narrower than STFT bins."""
    f_hz = torch.linspace(0, sample_rate / 2, n_freqs, dtype=torch.float64)
    mel = 2595.0 * torch.log10(1.0 + f_hz / 700.0)
    m = mel / mel[-1]
    centers = (torch.arange(num_bands, dtype=torch.float64) + 0.5) / num_bands
    bin_spacing = torch.empty_like(m)
    bin_spacing[1:-1] = (m[2:] - m[:-2]) / 2
    bin_spacing[0] = m[1] - m[0]
    bin_spacing[-1] = m[-1] - m[-2]
    idx = torch.searchsorted(m, centers).clamp(max=n_freqs - 1)
    width = torch.maximum(torch.full_like(centers, 1.0 / num_bands), bin_spacing[idx])
    bias = -0.5 * ((m[None, :] - centers[:, None]) / width[:, None]) ** 2
    return bias.clamp(min=floor).float()


class SwiGLU(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        hidden = int(dim * mult * 2 / 3)
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class BiasedCrossAttention(nn.Module):
    """Multi-head cross-attention with a learnable additive (heads, Q, K) positional bias."""

    def __init__(self, dim, heads, bias_init: torch.Tensor, kv_dim=None):
        super().__init__()
        kv_dim = kv_dim or dim
        assert dim % heads == 0
        self.heads = heads
        self.q_len, self.k_len = bias_init.shape
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(kv_dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(kv_dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.pos_bias = nn.Parameter(bias_init[None].repeat(heads, 1, 1).flatten().clone())

    def forward(self, q_in, kv_in):
        n = q_in.shape[0]
        h = self.heads
        q = self.to_q(self.norm_q(q_in)).view(n, self.q_len, h, -1).transpose(1, 2)
        k, v = self.to_kv(self.norm_kv(kv_in)).chunk(2, dim=-1)
        k = k.reshape(n, self.k_len, h, -1).transpose(1, 2)
        v = v.reshape(n, self.k_len, h, -1).transpose(1, 2)
        bias = self.pos_bias.view(1, h, self.q_len, self.k_len).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(n, -1, -1, -1))
        out = out.transpose(1, 2).reshape(n, self.q_len, -1)
        return self.to_out(out)


def _rows_apply(fn, rows, chunk_rows, use_checkpoint, *tensors):
    """Apply fn to row-chunks of tensors (rows = batch*time), optionally with activation checkpointing."""
    outs = []
    for s in range(0, rows, chunk_rows):
        part = [t[s:s + chunk_rows] for t in tensors]
        if use_checkpoint and torch.is_grad_enabled():
            outs.append(checkpoint(fn, *part, use_reentrant=False))
        else:
            outs.append(fn(*part))
    return torch.cat(outs, dim=0)


class SFCEncoder(nn.Module):
    def __init__(self, in_channels, n_freqs, d_sfc=192, num_bands=256, heads=8, d_model=512,
                 sample_rate=44100, ff_mult=4, chunk_rows=256):
        super().__init__()
        self.n_freqs, self.num_bands, self.d_sfc = n_freqs, num_bands, d_sfc
        self.chunk_rows = chunk_rows
        self.stem = nn.Conv2d(in_channels, d_sfc, kernel_size=3, padding=1)
        self.bin_emb = nn.Parameter(torch.randn(n_freqs * d_sfc) * 0.02)
        self.band_queries = nn.Parameter(torch.randn(num_bands * d_sfc) * 0.02)
        bias = mel_positional_bias(num_bands, n_freqs, sample_rate)
        self.attn = BiasedCrossAttention(d_sfc, heads, bias)
        self.ff = SwiGLU(d_sfc, ff_mult)
        self.out = nn.Sequential(nn.LayerNorm(d_sfc), nn.Linear(d_sfc, d_model))

    def stem_features(self, spec_in):
        """spec_in: (B, C, T, F) real -> per-bin features (B*T, F, d_sfc)."""
        h = F.gelu(self.stem(spec_in))
        b, d, t, f = h.shape
        h = h.permute(0, 2, 3, 1).reshape(b * t, f, d)
        return h + self.bin_emb.view(1, f, d).to(h.dtype)

    def _compress(self, h):
        q = self.band_queries.view(1, self.num_bands, self.d_sfc).to(h.dtype).expand(h.shape[0], -1, -1)
        x = q + self.attn(q, h)
        x = x + self.ff(x)
        return self.out(x)

    def forward(self, spec_in, use_checkpoint=False):
        b, _, t, _ = spec_in.shape
        h = self.stem_features(spec_in)
        x = _rows_apply(self._compress, h.shape[0], self.chunk_rows, use_checkpoint, h)
        return x.view(b, t, self.num_bands, -1), h


class SFCDecoder(nn.Module):
    def __init__(self, n_freqs, out_channels, d_sfc=192, num_bands=256, heads=8, d_model=512,
                 sample_rate=44100, ff_mult=4, chunk_rows=256):
        super().__init__()
        self.n_freqs, self.num_bands, self.d_sfc = n_freqs, num_bands, d_sfc
        self.chunk_rows = chunk_rows
        self.out_channels = out_channels
        self.in_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_sfc))
        self.bin_queries = nn.Parameter(torch.randn(n_freqs * d_sfc) * 0.02)
        bias = mel_positional_bias(num_bands, n_freqs, sample_rate).t().contiguous()
        self.attn = BiasedCrossAttention(d_sfc, heads, bias)
        self.ff = SwiGLU(d_sfc, ff_mult)
        self.head = nn.Sequential(nn.LayerNorm(d_sfc), nn.Linear(d_sfc, out_channels))

    def _expand(self, bands, bins):
        kv = self.in_proj(bands)
        q = bins + self.bin_queries.view(1, self.n_freqs, self.d_sfc).to(bins.dtype)
        x = q + self.attn(q, kv)
        x = x + self.ff(x)
        return self.head(x)

    def forward(self, bands, bin_feats, use_checkpoint=False):
        """bands: (B, T, Q, D); bin_feats: (B*T, F, d_sfc) -> (B, T, F, out_channels)."""
        b, t, q, d = bands.shape
        y = _rows_apply(self._expand, b * t, self.chunk_rows, use_checkpoint,
                        bands.reshape(b * t, q, d), bin_feats)
        return y.view(b, t, self.n_freqs, self.out_channels)
