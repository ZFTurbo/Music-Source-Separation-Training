# From https://github.com/orenegaillard/DR-RoFormer (MIT licence, Orène Gaillard). DESIGN.md, notes/ and tools/
# mentioned below refer to that repository.
# DR-RoFormer: frequency tokenizers / de-tokenizers.
# Original code (MIT). Designs:
#   * SFC-CA encoder/decoder: Saijo et al., "Input-Adaptive Spectral Feature Compression by
#     Sequence Modeling for Source Separation" (arXiv 2602.08671). Re-implemented from the paper
#     (notes/2602.08671.md); no code copied. Their repo's licence is not stated in the paper.
#   * Mel band-split + per-band MLP mask heads: Mel-Band RoFormer (2310.01809) / BSRNN (2209.15174),
#     re-implemented here for ablation B1.
#
# Shapes: spectra are real tensors [B, 2C, F, T] with channel order (ch0 re, ch0 im, ch1 re, ...).
# Tokens are [B, K, T, D]. Masks are returned as fp32 [B, n_out, F, T].
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .bands import band_prior_bias
from .layers import L2RMSNorm, RMSNorm, SwiGLU

SFC_ATTN_IMPLS = ("manual", "sdpa", "auto")


def _biased_cross_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
                            impl: str) -> torch.Tensor:
    """softmax(q k^T / sqrt(dh) + bias) v with fp32 softmax statistics.

    q: [h, Lq, dh] (learned queries, shared by every row), k, v: [N, h, Lk, dh],
    bias: [h, Lq, Lk] (fp32, learnable). Returns [N, h, Lq, dh] in v's dtype.
      manual: explicit logits/probabilities in fp32 (the original implementation).
      auto:   sdpa on CUDA, manual elsewhere.
      sdpa:   the same math through F.scaled_dot_product_attention (memory-efficient kernel on
              CUDA), so the [N, h, Lq, Lk] logits never reach memory. The head dim is zero-padded to
              a multiple of 8 (zeros change neither q.k nor the kept output columns) and the scale
              is passed explicitly; the bias is stored with an aligned row stride and broadcast over N.
    """
    N, dh = k.shape[0], k.shape[-1]
    if impl == "auto":                 # the fused kernels pay off on CUDA; CPU/MPS backward is faster manual
        impl = "sdpa" if k.is_cuda else "manual"
    if impl == "manual":
        logits = torch.matmul(q.to(k.dtype), k.transpose(-1, -2)).float() * dh ** -0.5
        probs = (logits + bias.float()).softmax(dim=-1)                     # fp32 softmax
        return torch.matmul(probs.to(v.dtype), v)
    if impl != "sdpa":
        raise ValueError(f"unknown sfc attention impl {impl!r} (expected one of {SFC_ATTN_IMPLS})")
    dt = v.dtype
    pad = (-dh) % 8
    q = q.to(dt)
    if pad:
        q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
    Lk = bias.shape[-1]
    lk_pad = (-Lk) % 16
    b = F.pad(bias.to(dt), (0, lk_pad))[..., :Lk] if lk_pad else bias.to(dt)   # row stride % 16 == 0
    out = F.scaled_dot_product_attention(q.unsqueeze(0).expand(N, *q.shape), k, v,
                                         attn_mask=b.unsqueeze(0).expand(N, *b.shape), scale=dh ** -0.5)
    return out[..., :dh] if pad else out


def _chunked(fn, x: torch.Tensor, chunk: int, dim: int, use_ckpt: bool) -> torch.Tensor:
    outs = []
    for s in range(0, x.shape[dim], chunk):
        xc = x.narrow(dim, s, min(chunk, x.shape[dim] - s))
        outs.append(checkpoint(fn, xc, use_reentrant=False) if use_ckpt else fn(xc))
    return torch.cat(outs, dim=dim)


class SFCEncoder(nn.Module):
    """Per-frame cross-attention from K learnable band queries to the F bins of that frame,
    with a learnable additive band-prior bias (H x K x F), then a SwiGLU FFN (Z = FFN(Z) + Z),
    then Conv2d(k3) over (band, time) to the token width."""

    def __init__(self, in_ch: int, ranges: List[Tuple[int, int]], n_bins: int, dim: int = 64,
                 heads: int = 4, out_dim: int = 256, chunk_frames: int = 64, gamma: float = 1.0,
                 attn_impl: str = "manual"):
        super().__init__()
        assert dim % heads == 0 and attn_impl in SFC_ATTN_IMPLS
        self.K, self.dim, self.heads, self.chunk, self.gamma = len(ranges), dim, heads, chunk_frames, gamma
        self.attn_impl = attn_impl
        self.conv_in = nn.Conv2d(in_ch, dim, 3, padding=1)
        self.norm_in = RMSNorm(dim)
        self.queries = nn.Parameter(torch.randn(self.K, dim) * 0.02)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.bias = nn.Parameter(band_prior_bias(ranges, n_bins).unsqueeze(0).repeat(heads, 1, 1))
        self.ffn = SwiGLU(dim, 2 * dim)
        self.conv_out = nn.Conv2d(dim, out_dim, 3, padding=1)
        self.norm_out = RMSNorm(out_dim)
        self.use_ckpt = False

    def _attend(self, z: torch.Tensor) -> torch.Tensor:          # z: [N, F, d]
        N, Fb, d = z.shape
        h, dh = self.heads, d // self.heads
        q = self.to_q(self.queries).reshape(self.K, h, dh).transpose(0, 1)       # [h, K, dh]
        k, v = self.to_kv(z).reshape(N, Fb, 2, h, dh).unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)                               # [N, h, F, dh]
        out = _biased_cross_attention(q, k, v, self.gamma * self.bias, self.attn_impl)   # [N, h, K, dh]
        out = self.to_out(out.transpose(1, 2).reshape(N, self.K, d))
        return out.float() + self.ffn(out).float()

    def forward(self, xr: torch.Tensor) -> torch.Tensor:             # [B, C_in, F, T]
        B = xr.shape[0]
        z = self.conv_in(xr)                                          # [B, d, F, T]
        T = z.shape[-1]
        z = self.norm_in(z.permute(0, 3, 2, 1))                       # [B, T, F, d]
        z = z.reshape(B * T, z.shape[2], self.dim)
        tok = _chunked(self._attend, z, self.chunk * B, 0, self.use_ckpt and self.training)
        tok = tok.reshape(B, T, self.K, self.dim).permute(0, 3, 2, 1)  # [B, d, K, T]
        tok = self.conv_out(tok)                                      # [B, D, K, T]
        return self.norm_out(tok.permute(0, 2, 3, 1))                 # [B, K, T, D]


class SFCDecoder(nn.Module):
    """Per-frame cross-attention from F learnable bin queries to the K tokens of that frame
    (bias initialised to the transpose of the encoder prior), SwiGLU FFN per bin, then Conv2d(k3)
    over (bin, time) to the mask channels."""

    def __init__(self, in_dim: int, ranges: List[Tuple[int, int]], n_bins: int, out_ch: int,
                 dim: int = 64, heads: int = 4, chunk_frames: int = 64, gamma: float = 1.0,
                 attn_impl: str = "manual"):
        super().__init__()
        assert dim % heads == 0 and attn_impl in SFC_ATTN_IMPLS
        self.K, self.F, self.dim, self.heads, self.chunk, self.gamma = len(ranges), n_bins, dim, heads, chunk_frames, gamma
        self.attn_impl = attn_impl
        self.conv_in = nn.Conv2d(in_dim, dim, 3, padding=1)
        self.norm_in = RMSNorm(dim)
        self.queries = nn.Parameter(torch.randn(n_bins, dim) * 0.02)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.bias = nn.Parameter(band_prior_bias(ranges, n_bins).t().unsqueeze(0).repeat(heads, 1, 1))
        self.ffn = SwiGLU(dim, 2 * dim)
        self.conv_out = nn.Conv2d(dim, out_ch, 3, padding=1)
        self.use_ckpt = False

    def _attend(self, tok: torch.Tensor) -> torch.Tensor:          # tok: [N, K, d]
        N, K, d = tok.shape
        h, dh = self.heads, d // self.heads
        q = self.to_q(self.queries).reshape(self.F, h, dh).transpose(0, 1)      # [h, F, dh]
        k, v = self.to_kv(tok).reshape(N, K, 2, h, dh).unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)                              # [N, h, K, dh]
        out = _biased_cross_attention(q, k, v, self.gamma * self.bias, self.attn_impl)   # [N, h, F, dh]
        out = self.to_out(out.transpose(1, 2).reshape(N, self.F, d))
        return (out.float() + self.ffn(out).float()).to(out.dtype)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:            # [B, K, T, D]
        B, K, T, _ = tok.shape
        z = self.conv_in(tok.permute(0, 3, 1, 2))                     # [B, d, K, T]
        z = self.norm_in(z.permute(0, 3, 2, 1)).reshape(B * T, K, self.dim)
        out = _chunked(self._attend, z, self.chunk * B, 0, self.use_ckpt and self.training)
        out = out.reshape(B, T, self.F, self.dim).permute(0, 3, 2, 1)  # [B, d, F, T]
        return self.conv_out(out).float()                             # [B, out_ch, F, T]


class BandSplitEncoder(nn.Module):
    """Band-split tokenizer: per band RMSNorm + Linear over its (bins x 2C) values, flattened bin-major
    (f, channel, re/im). Mel bands: ablation B1. With BS-RoFormer's bands and norm="l2" it is BS-RoFormer's
    BandSplit exactly (its (f s c) packing is the same order), so its weights load (tokenizer bs_bandsplit)."""

    def __init__(self, ranges: List[Tuple[int, int]], in_ch: int, out_dim: int, norm: str = "rms"):
        super().__init__()
        self.ranges = ranges
        dims = [(e - s + 1) * in_ch for s, e in ranges]
        Norm = {"rms": RMSNorm, "l2": L2RMSNorm}[norm]
        self.norms = nn.ModuleList([Norm(d) for d in dims])
        self.projs = nn.ModuleList([nn.Linear(d, out_dim) for d in dims])

    def forward(self, xr: torch.Tensor) -> torch.Tensor:             # [B, C_in, F, T]
        B, _, _, T = xr.shape
        x = xr.permute(0, 3, 2, 1)                                    # [B, T, F, C_in]
        toks = [proj(norm(x[:, :, s:e + 1].reshape(B, T, -1)))
                for (s, e), norm, proj in zip(self.ranges, self.norms, self.projs)]
        return torch.stack(toks, dim=1)                               # [B, K, T, D]


class BandMaskHeads(nn.Module):
    """Per-band MLP (D -> mult*D, Tanh -> 2*out, GLU) mask heads; overlapping bins averaged. final_norm: an
    L2RMSNorm over the tokens first, as BS-RoFormer's final_norm before its mask estimators (bs_bandsplit)."""

    def __init__(self, ranges: List[Tuple[int, int]], in_dim: int, out_per_bin: int, n_bins: int, mult: int = 4,
                 final_norm: bool = False):
        super().__init__()
        self.ranges, self.out_per_bin, self.n_bins = ranges, out_per_bin, n_bins
        self.norm = L2RMSNorm(in_dim) if final_norm else None
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, mult * in_dim), nn.Tanh(),
                          nn.Linear(mult * in_dim, 2 * (e - s + 1) * out_per_bin), nn.GLU(dim=-1))
            for s, e in ranges])
        count = torch.zeros(n_bins)
        for s, e in ranges:
            count[s:e + 1] += 1
        self.register_buffer("count", count, persistent=False)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:            # [B, K, T, D]
        B, K, T, _ = tok.shape
        if self.norm is not None:
            tok = self.norm(tok)
        acc = tok.new_zeros(B, T, self.n_bins, self.out_per_bin, dtype=torch.float32)
        for k, ((s, e), mlp) in enumerate(zip(self.ranges, self.mlps)):
            m = mlp(tok[:, k]).float().reshape(B, T, e - s + 1, self.out_per_bin)
            acc[:, :, s:e + 1] += m
        acc = acc / self.count.view(1, 1, -1, 1)
        return acc.permute(0, 3, 2, 1)                                # [B, out, F, T]
