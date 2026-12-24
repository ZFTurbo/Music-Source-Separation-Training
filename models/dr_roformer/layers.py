# From https://github.com/orenegaillard/DR-RoFormer (MIT licence, Orène Gaillard). DESIGN.md, notes/ and tools/
# mentioned below refer to that repository.
# DR-RoFormer: shared layers.
# Original code for this project (MIT licence, see README). No third-party code copied; the
# designs follow the papers cited in DESIGN.md (RoPE: Su et al.; SwiGLU: Shazeer; axial RoFormer:
# BS-RoFormer 2309.02612; GEGLU fusion: SubRoformer 2611.08130).
#
# fp16-safety conventions used throughout:
#   * RMSNorm statistics are computed in fp32.
#   * The residual stream is kept in fp32; sub-layer outputs are cast up before the add.
#   * The "math_fp32" attention fallback computes softmax in fp32.
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

try:  # PyTorch >= 2.3
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _HAS_SDPA_KERNEL = True
except ImportError:  # pragma: no cover
    _HAS_SDPA_KERNEL = False


# ---------------------------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """RMSNorm over the last dim with fp32 statistics; returns the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class L2RMSNorm(nn.Module):
    """BS-RoFormer's RMSNorm: x / max(||x||, 1e-12) * sqrt(dim) * weight, in fp32. Same as RMSNorm except
    near zero: RMSNorm's eps 1e-6 on the mean square damps small inputs, and the band-split tokenizer sees
    quiet bands whose mean square is about that size. Used where BS-RoFormer weights load (bs_bandsplit)."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim=-1) * self.scale * self.weight.float()).to(x.dtype)


# ---------------------------------------------------------------------------------------------
# Rotary position embedding (rotate-half form), applied in fp32
# ---------------------------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    def __init__(self, dim_head: int, theta: float = 10000.0):
        super().__init__()
        assert dim_head % 2 == 0
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim_head, 2, dtype=torch.float32) / dim_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, n: int, device: torch.device):
        t = torch.arange(n, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))          # [n, d/2]
        emb = torch.cat((freqs, freqs), dim=-1)                    # [n, d]
        return emb.cos(), emb.sin()

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [..., n, d]; cos/sin: [n, d]. Computed in fp32, returned in x.dtype."""
        xf = x.float()
        x1, x2 = xf.chunk(2, dim=-1)
        rot = torch.cat((-x2, x1), dim=-1)
        return (xf * cos + rot * sin).to(x.dtype)


# ---------------------------------------------------------------------------------------------
# Attention kernel selection
# ---------------------------------------------------------------------------------------------
_BACKENDS = {
    "flash": "FLASH_ATTENTION",
    "efficient": "EFFICIENT_ATTENTION",
    "math": "MATH",
    "cudnn": "CUDNN_ATTENTION",
}


def attention(q, k, v, backend: str = "auto", bias: Optional[torch.Tensor] = None,
              dropout_p: float = 0.0, training: bool = False) -> torch.Tensor:
    """q, k, v: [b, h, n, d]. backend: auto | flash | efficient | math | cudnn | math_fp32."""
    if backend == "math_fp32":
        scale = q.shape[-1] ** -0.5
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
        if bias is not None:
            logits = logits + bias.float()
        probs = logits.softmax(dim=-1)
        if dropout_p > 0 and training:
            probs = F.dropout(probs, p=dropout_p)
        return torch.matmul(probs.to(v.dtype), v)
    ctx = nullcontext()
    if backend != "auto" and q.is_cuda and _HAS_SDPA_KERNEL:
        ctx = sdpa_kernel([getattr(SDPBackend, _BACKENDS[backend])])
    with ctx:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if bias is None else bias.to(q.dtype),
            dropout_p=dropout_p if training else 0.0)


# ---------------------------------------------------------------------------------------------
# Self-attention and feed-forward sub-layers (pre-norm; callers add the residual)
# ---------------------------------------------------------------------------------------------
class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int = 64, rope: bool = True,
                 n_unrotated: int = 0, backend: str = "auto", dropout: float = 0.0,
                 qk_norm: bool = False, gates: bool = False):
        super().__init__()
        self.heads, self.dim_head = heads, dim_head
        inner = heads * dim_head
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.rope = RotaryEmbedding(dim_head) if rope else None
        self.n_unrotated = n_unrotated     # leading tokens (registers) that get no RoPE
        self.backend, self.dropout = backend, dropout
        self.q_norm = RMSNorm(dim_head) if qk_norm else None
        self.k_norm = RMSNorm(dim_head) if qk_norm else None
        # per-head output gates sigmoid(W x + b), as in BS-RoFormer's attention (lets its weights load as is)
        self.to_gates = nn.Linear(dim, heads) if gates else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        xn = self.norm(x)
        q, k, v = self.to_qkv(xn).chunk(3, dim=-1)
        q, k, v = (t.reshape(b, n, self.heads, self.dim_head).transpose(1, 2) for t in (q, k, v))
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            s = self.n_unrotated
            cos, sin = self.rope.cos_sin(n - s, x.device)
            if s:
                q = torch.cat((q[:, :, :s], RotaryEmbedding.apply(q[:, :, s:], cos, sin)), dim=2)
                k = torch.cat((k[:, :, :s], RotaryEmbedding.apply(k[:, :, s:], cos, sin)), dim=2)
            else:
                q, k = RotaryEmbedding.apply(q, cos, sin), RotaryEmbedding.apply(k, cos, sin)
        out = attention(q, k, v, self.backend, dropout_p=self.dropout, training=self.training)
        if self.to_gates is not None:
            out = out * self.to_gates(xn).transpose(1, 2).unsqueeze(-1).sigmoid().to(out.dtype)
        out = out.transpose(1, 2).reshape(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class SwiGLU(nn.Module):
    """Pre-norm SwiGLU FFN; optional depthwise conv over the sequence axis (ConvSwiGLU-lite)."""

    def __init__(self, dim: int, hidden: int, dropout: float = 0.0, conv_kernel: int = 0):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_in = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_out = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.conv = (nn.Conv1d(hidden, hidden, conv_kernel, padding=conv_kernel // 2, groups=hidden)
                     if conv_kernel > 0 else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, g = self.w_in(self.norm(x)).chunk(2, dim=-1)
        if self.conv is not None:     # x: [b, n, d] -> conv over n
            n = a.shape[1]
            a = self.conv(a.transpose(1, 2))[..., :n].transpose(1, 2)
        return self.w_out(self.drop(F.silu(g) * a))


class GeluFFN(nn.Module):
    """Pre-norm 4x GELU MLP with biases: the feed-forward of BS-RoFormer / Mel-Band RoFormer, so their
    weights can load into DR-RoFormer's body (body_ffn: gelu)."""

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_in = nn.Linear(dim, mult * dim)
        self.w_out = nn.Linear(mult * dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(self.drop(F.gelu(self.w_in(self.norm(x)))))


def swiglu_hidden(dim: int) -> int:
    """Hidden width giving the parameter count of a 4x GELU MLP (8 d^2), rounded to 64."""
    return max(64, int(round(8 * dim / 3 / 64.0)) * 64)


class TransformerLayer(nn.Module):
    """x + attn(x); x + ffn(x). The residual stream stays fp32."""

    def __init__(self, dim, heads, dim_head=64, rope=True, n_unrotated=0, backend="auto",
                 attn_dropout=0.0, ff_dropout=0.0, ffn_conv_kernel=0, qk_norm=False,
                 n_experts=1, expert_groups=None, attn_gates=False, ffn="swiglu"):
        super().__init__()
        self.attn = SelfAttention(dim, heads, dim_head, rope, n_unrotated, backend, attn_dropout, qk_norm,
                                  gates=attn_gates)
        hidden = swiglu_hidden(dim)
        self.n_experts = n_experts
        if ffn not in ("swiglu", "gelu"):
            raise ValueError(f"ffn must be swiglu or gelu, got {ffn!r}")
        if ffn == "gelu" and (n_experts != 1 or ffn_conv_kernel):
            raise ValueError("ffn=gelu supports neither experts nor ffn_conv_kernel")
        if ffn == "gelu":
            self.ffn = GeluFFN(dim, 4, ff_dropout)
        elif n_experts == 1:
            self.ffn = SwiGLU(dim, hidden, ff_dropout, ffn_conv_kernel)
        else:
            self.ffn = nn.ModuleList([SwiGLU(dim, hidden, ff_dropout, ffn_conv_kernel) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor, group_slices=None) -> torch.Tensor:
        x = x.float() + self.attn(x).float()
        if self.n_experts == 1:
            return x + self.ffn(x).float()
        # static band-group experts: x is [B*K, T, D] laid out band-major; group_slices gives, per
        # expert, the band indices it owns (see DRRoFormer); computed by the caller.
        out = torch.empty_like(x)
        for e, idx in enumerate(group_slices):
            out[idx] = x[idx] + self.ffn[e](x[idx]).float()
        return out


# ---------------------------------------------------------------------------------------------
# Fine-path temporal mixer and fusion
# ---------------------------------------------------------------------------------------------
class TemporalConvMixer(nn.Module):
    """ConvNeXt-style mixer over time for each band: depthwise Conv1d -> SwiGLU, residual."""

    def __init__(self, dim: int, kernel: int = 7):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.ffn = SwiGLU(dim, swiglu_hidden(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B*K, T, D]
        n = x.shape[1]
        h = self.dw(x.transpose(1, 2))[..., :n].transpose(1, 2)   # autocast casts conv inputs
        return x.float() + self.ffn(h).float()


class GatedFusion(nn.Module):
    """GEGLU gated residual fusion (SubRoformer Eq. 16): y + W_o(GELU(W_g u) * W_v u), u = [skip; y]."""

    def __init__(self, dim: int, mode: str = "geglu"):
        super().__init__()
        self.mode = mode
        if mode == "geglu":
            self.norm = RMSNorm(2 * dim)
            self.w_gv = nn.Linear(2 * dim, 4 * dim, bias=False)
            self.w_o = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, skip: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return y
        if self.mode == "add":
            return y.float() + skip.float()
        u = self.norm(torch.cat((skip, y.to(skip.dtype)), dim=-1))
        g, v = self.w_gv(u).chunk(2, dim=-1)
        return y.float() + self.w_o(F.gelu(g) * v).float()


def scale_residual_outputs(module: nn.Module, n_layers: int) -> None:
    """GPT-2-style init: shrink the output projections of residual branches by 1/sqrt(2 n_layers)."""
    s = 1.0 / math.sqrt(2.0 * max(1, n_layers))
    for m in module.modules():
        if isinstance(m, SelfAttention):
            m.to_out.weight.data.mul_(s)
        if isinstance(m, (SwiGLU, GeluFFN)):
            m.w_out.weight.data.mul_(s)
