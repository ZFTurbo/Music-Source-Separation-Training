# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rotary position embeddings shared by the encoder and the separator."""

import torch
from torch import Tensor


def rotary_embedding(angles: Tensor) -> Tensor:
    """Returns the cosines and sines of ``angles`` [length, head_dim / 2], stacked in the last dimension."""
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def apply_rotary(x: Tensor, rotary: Tensor) -> Tensor:
    """Rotates each pair of adjacent channels of ``x`` [..., length, head_dim]."""
    if not torch.compiler.is_compiling():  # faster in eager mode, but torch.compile cannot fuse complex numbers
        pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)).contiguous())
        return torch.view_as_real(pairs * torch.view_as_complex(rotary)).flatten(-2).type_as(x)
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = rotary.unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).type_as(x)
