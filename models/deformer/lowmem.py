# Adapted from deformer/model/deformer.py and deformer/model/blocks.py of
# https://github.com/facebookresearch/DeFormer (commit 5adac7a7b51d), Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under CC-BY-NC 4.0 like the rest of this folder (see LICENSE and NOTICE.md).
# Changes: the inference forward pass is split into chunks to fit 16 GB GPUs; the weights and the math are unchanged.
"""Lower-memory inference for DeFormer.

Upstream runs the whole De-Mix bottleneck on all B*Fr (time attention) and B*T (frequency attention)
sequences at once and decodes all K slots in one batch. For one 4 s window of DeFormer-S that needs about
9 GB for the bottleneck and more than 16 GB for the decoder. Every one of those rows is processed
independently, so `DeFormerLowMem` runs them in chunks when the model is not training:

* `attention_chunk_rows`: sequences per attention / MLP call in the De-Mix blocks;
* `slots_per_decode`: slots per pass through the shared decoder.

Outputs match upstream up to floating-point summation order. Training (`model.train()`) and the additivity
probe use the upstream forward unchanged. The state_dict keys are those of `DeFormer`.
"""
from __future__ import annotations

import typing as tp

import torch
import torch.nn.functional as F

from .blocks import AxialJointBlock, PerSlotReadout
from .deformer import DeFormer, DeFormerConfig


def _rows(fn: tp.Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, rows: int) -> torch.Tensor:
    """Apply a row-wise function to x [N, ...] in chunks of `rows` rows."""
    if rows <= 0 or x.shape[0] <= rows:
        return fn(x)
    return torch.cat([fn(chunk) for chunk in x.split(rows)], dim=0)


def _axial_block(block: AxialJointBlock, x: torch.Tensor, rows: int) -> torch.Tensor:
    """AxialJointBlock.forward with the sequences processed in chunks: x [B, K, Fr, T, C] -> same shape."""
    B, K, Fr, T, C = x.shape
    h = _rows(block.time_attn, x.permute(0, 2, 1, 3, 4).reshape(B * Fr, K * T, C), rows)
    x = h.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
    h = _rows(block.freq_attn, x.permute(0, 3, 1, 2, 4).reshape(B * T, K * Fr, C), rows)
    x = h.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
    return _rows(block.mlp, x.reshape(-1, C), rows * K * max(Fr, T)).view(B, K, Fr, T, C)


class DeFormerLowMem(DeFormer):
    def __init__(self, cfg: DeFormerConfig, slots_per_decode: tp.Optional[int] = 1,
                 attention_chunk_rows: tp.Optional[int] = 32):
        super().__init__(cfg)
        self.slots_per_decode = slots_per_decode
        self.attention_chunk_rows = attention_chunk_rows

    def _bottleneck(self, latent: torch.Tensor) -> torch.Tensor:
        """DeMixBottleneck.forward with chunked blocks: latent [B, C, Fr, T] -> slots [B, K, Fr, T, C]."""
        b = self.bottleneck
        B, C, Fr, T = latent.shape
        h = b.expand(latent.permute(0, 2, 3, 1)).view(B, Fr, T, b.n_slots, b.width)
        h = h.permute(0, 3, 1, 2, 4) + b.embed
        for block in b.blocks:
            h = _axial_block(block, h, self.attention_chunk_rows or 0)
        return b.contract(h) * b.affine_scale + b.affine_shift

    def _decode_slots(self, slots: torch.Tensor, levels: list, ids: tp.List[int]) -> torch.Tensor:
        """Shared decoder for the slots `ids`: slots [B, K, Fr, T, C] -> spectrograms [B*len(ids), 2C, F, T]."""
        B = slots.shape[0]
        x = slots[:, ids].permute(0, 1, 4, 2, 3).flatten(0, 1)
        for fusion, upsample, (skip, sizes, sizes_in) in zip(self.fusions, self.upsamplers, reversed(levels)):
            x = fusion(x, skip.repeat_interleave(len(ids), dim=0))
            if isinstance(upsample, PerSlotReadout):
                xs = x.view(B, len(ids), *x.shape[1:])
                x = torch.stack([upsample.slots[s](xs[:, j], sizes, sizes_in) for j, s in enumerate(ids)],
                                dim=1).flatten(0, 1)
            else:
                x = upsample(x, sizes, sizes_in)
        return x

    def forward(self, mix: torch.Tensor, additivity_mask: tp.Optional[torch.Tensor] = None):
        if self.training or additivity_mask is not None:
            return super().forward(mix, additivity_mask)
        B, _, L = mix.shape
        assert L == self.cfg.segment_samples, f"expected {self.cfg.segment_samples} samples, got {L}"
        spec = self._stft(F.pad(mix, (0, self.cfg.stft_padding())))
        step = self.slots_per_decode or self.n_slots
        specs = []
        with self._body_autocast(spec):
            latent, levels = self._encode(spec)
            slots = self._bottleneck(latent)
            for start in range(0, self.n_slots, step):
                specs.append(self._decode_slots(slots, levels, list(range(start, min(start + step, self.n_slots)))))
        stems = [self._istft(s, B) for s in specs]                           # each [B, k, C, L_padded]
        return torch.cat(stems, dim=1)[..., :L]


def build_deformer(model_config: dict) -> DeFormerLowMem:
    """config.model -> model: the DeFormerConfig fields plus `slots_per_decode` and `attention_chunk_rows`."""
    fields = dict(model_config)
    kwargs = {k: fields.pop(k) for k in ('slots_per_decode', 'attention_chunk_rows') if k in fields}
    return DeFormerLowMem(DeFormerConfig(**fields), **kwargs)
