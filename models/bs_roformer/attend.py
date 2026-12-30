from functools import wraps
from packaging import version
from collections import namedtuple

import os
import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, reduce

# constants

FlashAttentionConfig = namedtuple('FlashAttentionConfig', ['enable_flash', 'enable_math', 'enable_mem_efficient'])

try:
    from torch.nn.attention import sdpa_kernel, SDPBackend
    INFERENCE_SDPA_BACKENDS = [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    _HAS_SDPA_KERNEL = True
except ImportError:
    _HAS_SDPA_KERNEL = False

# positions that run_in_slices processes at a time, for the devices where this helps
SLICE_POSITIONS = {'cpu': 28000, 'xpu': 7000}

# helpers

def exists(val):
    return val is not None

def default(v, d):
    return v if exists(v) else d

def once(fn):
    called = False
    @wraps(fn)
    def inner(x):
        nonlocal called
        if called:
            return
        called = True
        return fn(x)
    return inner

print_once = once(print)

def rotate_queries_and_keys(rotary_embed, q, k):
    """
    Apply a RotaryEmbedding (default 'lang' frequencies) to queries and keys of shape (batch, heads, length, dim).

    Inference on CPU and Intel GPU: every pair of features is rotated with a single multiplication of complex numbers.
    The result is the same except for rounding, ~9x faster on CPU than `rotate_queries_or_keys` and without its large
    temporary tensors.
    """
    freqs = rotary_embed.freqs
    if (
        q.device.type not in ('cpu', 'xpu') or q.dtype != torch.float32 or freqs.dtype != torch.float32
        or torch.is_grad_enabled() or q.shape[-1] != 2 * len(freqs)
    ):
        return rotary_embed.rotate_queries_or_keys(q), rotary_embed.rotate_queries_or_keys(k)

    angles = torch.arange(q.shape[-2], dtype=freqs.dtype, device=q.device)[:, None] * freqs
    rotation = torch.complex(angles.cos(), angles.sin())

    def rotate(t):
        pairs = torch.view_as_complex(t.unflatten(-1, (-1, 2)))
        return torch.view_as_real(pairs * rotation).flatten(-2)

    return rotate(q), rotate(k)

def run_in_slices(fn, x, max_positions=None):
    """
    Compute fn(x), where every sequence of x (batch, length, dim) is processed on its own.

    Inference on CPU and Intel GPU: the batch is cut into slices of about `max_positions` positions, so the temporary
    tensors stay small. On CPU this is ~15% faster and takes less memory. On an integrated Intel GPU the attention
    doesn't fit in the memory without it, and a long calculation makes Windows restart the driver.
    """
    max_positions = max_positions or SLICE_POSITIONS.get(x.device.type)
    if max_positions is None or torch.is_grad_enabled():
        return fn(x)
    size = max(1, max_positions // x.shape[1])
    if len(x) <= size:
        return fn(x)

    out = torch.empty_like(x)
    for start in range(0, len(x), size):
        out[start:start + size] = fn(x[start:start + size])
    return out

# main class

class Attend(nn.Module):
    def __init__(
        self,
        dropout = 0.,
        flash = False,
        scale = None
    ):
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)

        self.flash = flash
        assert not (flash and version.parse(torch.__version__) < version.parse('2.0.0')), 'in order to use flash attention, you must be using pytorch 2.0 or above'

        # determine efficient attention configs for cuda and cpu

        self.cpu_config = FlashAttentionConfig(True, True, True)
        self.cuda_config = None

        if not torch.cuda.is_available() or not flash:
            return

        if torch.version.hip is not None:
            print_once('ROCm/HIP GPU detected, enabling flash, mem efficient, and math attention if input tensor is on cuda')
            self.cuda_config = FlashAttentionConfig(True, True, True)
            return

        device_properties = torch.cuda.get_device_properties(torch.device('cuda'))
        device_version = version.parse(f'{device_properties.major}.{device_properties.minor}')

        if device_version >= version.parse('8.0'):
            if os.name == 'nt':
                print_once('Windows OS detected, using math or mem efficient attention if input tensor is on cuda')
                self.cuda_config = FlashAttentionConfig(False, True, True)
            else:
                print_once('GPU Compute Capability equal or above 8.0, using flash attention if input tensor is on cuda')
                self.cuda_config = FlashAttentionConfig(True, False, False)
        else:
            print_once('GPU Compute Capability below 8.0, using math or mem efficient attention if input tensor is on cuda')
            self.cuda_config = FlashAttentionConfig(False, True, True)

    def flash_attn(self, q, k, v):
        _, heads, q_len, _, k_len, is_cuda, device = *q.shape, k.shape[-2], q.is_cuda, q.device

        if exists(self.scale):
            default_scale = q.shape[-1] ** -0.5
            q = q * (self.scale / default_scale)

        # inference on cuda: prefer cuDNN attention (available on Windows builds, ~1.9x faster than
        # mem efficient kernel for long sequences on Ampere/Blackwell), fall back to the others if unsupported
        if is_cuda and not self.training and _HAS_SDPA_KERNEL:
            with sdpa_kernel(INFERENCE_SDPA_BACKENDS, set_priority=True):
                return F.scaled_dot_product_attention(q, k, v)

        # Check if there is a compatible device for flash attention

        config = self.cuda_config if is_cuda else self.cpu_config

        # pytorch 2.0 flash attn: q, k, v, mask, dropout, softmax_scale

        with torch.backends.cuda.sdp_kernel(**config._asdict()):
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p = self.dropout if self.training else 0.
            )

        return out

    def forward(self, q, k, v):
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """

        q_len, k_len, device = q.shape[-2], k.shape[-2], q.device

        scale = default(self.scale, q.shape[-1] ** -0.5)

        if self.flash:
            return self.flash_attn(q, k, v)

        # similarity

        sim = einsum(f"b h i d, b h j d -> b h i j", q, k) * scale

        # attention

        attn = sim.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        # aggregate values

        out = einsum(f"b h i j, b h j d -> b h i d", attn, v)

        return out
