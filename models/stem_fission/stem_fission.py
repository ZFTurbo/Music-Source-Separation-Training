"""
Official Stem Fission networks (https://github.com/facebookresearch/stem-fission, MIT) behind the MSST model interface.

A frozen audio encoder describes the mixture, and one or several separators mask its spectrogram given
these features. The networks are in encoder.py and separator.py; this file loads the released weights,
puts the stems in the order of the config and computes the training loss.
"""
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.stem_fission.encoder import AudioEncoder, EncoderConfig
from models.stem_fission.separator import CHANNELS, Separator, SeparatorConfig, SpectralAttention, TransformerBlock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Encoders are frozen, so all copies of the model in a process (e.g. EMA) share one per device
_ENCODERS: Dict[Tuple, AudioEncoder] = {}


def load_weights(path: str) -> Dict[str, torch.Tensor]:
    """Read a released file. A relative path is looked up in the current directory, then in the repo root."""
    candidates = [path] if os.path.isabs(path) else [path, os.path.join(REPO_ROOT, path)]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return torch.load(candidate, map_location='cpu', weights_only=True)
    raise FileNotFoundError(
        f"Stem Fission weights not found: {path}. Download them from "
        "https://huggingface.co/facebook/stem-fission, see docs/stem_fission.md")


def get_encoder(checkpoint: Optional[str], config: EncoderConfig, device: torch.device) -> AudioEncoder:
    """Frozen encoder on `device`, in bf16 on CUDA like the official code and in fp32 elsewhere."""
    key = (checkpoint, config, str(device))
    if key not in _ENCODERS:
        encoder = AudioEncoder(config)
        if checkpoint:
            encoder.load_state_dict(load_weights(checkpoint))
        else:
            warnings.warn('Stem Fission: no encoder_checkpoint given, using a RANDOMLY initialised encoder')
        dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
        _ENCODERS[key] = encoder.to(device, dtype).eval().requires_grad_(False)
    return _ENCODERS[key]


class StemFission(nn.Module):
    """
    Args:
        stems: Stems to return, in the order of `training.instruments` (or only `training.target_instrument`).
        separators: Released separators, each with its output `stems` in order and its `checkpoint`
            (None: no weights are loaded). Those that `stems` don't need are not built.
        residual: Stem computed as the mixture minus all the others.
        encoder_checkpoint: Weights of the frozen encoder. They are never saved in MSST checkpoints.
        encoder_dim, encoder_depth, encoder_heads: Size of the encoder.
        encoder_loudest_channel: Encode the louder channel instead of the mean of both (dereverb-v1-Large).
        refinement_passes: Passes that the separators were trained with, 0 for a single-pass model.
        inference_passes: Passes in inference. Default: refinement_passes.
        pass_loss_weights: Weight of every pass in the loss. Default: 1, 2, 3, ...
        use_torch_checkpoint: Recompute activations in the backward pass, to train with much less memory.
        checkpoint_chunks: Parts that the attention blocks are split into for that: more parts, less memory.
        The other arguments are described in SeparatorConfig.
    """

    def __init__(
            self,
            *,
            stems: Sequence[str],
            separators: Sequence[dict],
            residual: Optional[str] = None,
            encoder_checkpoint: Optional[str] = None,
            encoder_dim: int = 1280,
            encoder_depth: int = 32,
            encoder_heads: int = 16,
            encoder_loudest_channel: bool = False,
            dim: int = 512,
            heads: int = 8,
            bands: int = 256,
            spectral_dim: int = 192,
            spectral_heads: int = 8,
            strides: Sequence[int] = (1,) * 8,
            conv_kernel: int = 0,
            value_gain: bool = False,
            band_bias: bool = False,
            refinement_passes: int = 0,
            inference_passes: Optional[int] = None,
            pass_loss_weights: Optional[Sequence[float]] = None,
            multi_stft_resolution_loss_weight: float = 1.0,
            multi_stft_resolutions_window_sizes: Sequence[int] = (4096, 2048, 1024, 512, 256),
            multi_stft_hop_size: int = 147,
            use_torch_checkpoint: bool = False,
            checkpoint_chunks: int = 8,
    ):
        super().__init__()
        self.stems = list(stems)
        self.residual = residual
        self.encoder_checkpoint = encoder_checkpoint
        self.encoder_config = EncoderConfig(
            dim=encoder_dim, depth=encoder_depth, heads=encoder_heads, loudest_channel=encoder_loudest_channel)

        outputs = [name for separator in separators for name in separator['stems']]
        unknown = set(self.stems) - set(outputs) - {residual}
        if unknown or not self.stems:
            raise ValueError(f'stems must be some of {outputs + [residual] * bool(residual)}, got {self.stems}')

        self.separators = nn.ModuleDict()
        self.separator_stems = []
        for separator in separators:
            names = list(separator['stems'])
            if residual not in self.stems and not set(names) & set(self.stems):
                continue
            network = Separator(SeparatorConfig(
                stems=len(names), dim=dim, heads=heads, bands=bands, spectral_dim=spectral_dim,
                spectral_heads=spectral_heads, feature_layers=encoder_depth + 1,
                refinement_passes=refinement_passes, strides=tuple(strides), conv_kernel=conv_kernel,
                value_gain=value_gain, band_bias=band_bias, use_checkpoint=use_torch_checkpoint,
                checkpoint_chunks=checkpoint_chunks,
            ))
            if separator.get('checkpoint'):
                network.load_state_dict(load_weights(separator['checkpoint']))
            self.separators['_'.join(names)] = network
            self.separator_stems.append(names)

        self.train_passes = max(1, refinement_passes)
        self.inference_passes = inference_passes or self.train_passes
        weights = list(pass_loss_weights or range(1, self.train_passes + 1))
        if len(weights) != self.train_passes:
            raise ValueError(f'pass_loss_weights must have {self.train_passes} values, got {weights}')
        self.pass_loss_weights = weights

        self.multi_stft_resolution_loss_weight = multi_stft_resolution_loss_weight
        self.multi_stft_resolutions_window_sizes = tuple(multi_stft_resolutions_window_sizes)
        self.multi_stft_hop_size = multi_stft_hop_size

    def half_inference(self):
        """Convert the separators to bf16 for `--half`: pure bf16 without autocast, like the official code."""
        print('Use bf16 for the Stem Fission separators (STFT / iSTFT stay in fp32)')
        self.separators.to(torch.bfloat16)

    def compile_blocks(self):
        """Compile the attention blocks of the separators for `--compile` (the whole model is too large for it)."""
        for module in self.separators.modules():
            if isinstance(module, TransformerBlock):
                module.compile(dynamic=False)
            elif isinstance(module, SpectralAttention):
                module._attend = torch.compile(module._attend, dynamic=False)

    @torch.no_grad()
    def _features(self, mixture):
        """Encoder features (B, frames, layers, channels), without gradients."""
        encoder = get_encoder(self.encoder_checkpoint, self.encoder_config, mixture.device)
        with torch.autocast(mixture.device.type, enabled=False):
            return encoder(mixture.float())

    def _separate(self, mixture, passes) -> List[torch.Tensor]:
        """Estimates (B, stems, channels, samples) after every pass."""
        features = self._features(mixture).to(next(self.parameters()).dtype)
        networks = [network.forward_passes(mixture, features, passes) for network in self.separators.values()]
        results = []
        for estimates in zip(*networks):
            found = {}
            for names, estimate in zip(self.separator_stems, estimates):
                found.update(zip(names, estimate.unbind(1)))
            if self.residual in self.stems:
                found[self.residual] = mixture - sum(found.values())
            results.append(torch.stack([found[name] for name in self.stems], dim=1))
        return results

    def forward(self, raw_audio, target=None, active_stem_ids=None, return_loss_breakdown=False):
        if raw_audio.ndim != 3 or raw_audio.shape[1] != CHANNELS:
            raise ValueError(f'expected stereo audio (batch, 2, samples), got {tuple(raw_audio.shape)}')
        estimates = self._separate(raw_audio, self.train_passes if self.training else self.inference_passes)
        ids = list(range(len(self.stems)) if active_stem_ids is None else active_stem_ids)

        if target is None:
            audio = estimates[-1][:, ids]
            return audio.squeeze(1) if len(ids) == 1 else audio

        if target.ndim == 3:
            target = target.unsqueeze(1)
        if target.shape[1] == len(self.stems):
            target = target[:, ids]
        # with more passes than in training, the last weight is repeated
        weights = [self.pass_loss_weights[min(i, self.train_passes - 1)] for i in range(len(estimates))]
        l1_sum, stft_sum = 0., 0.
        for weight, estimate in zip(weights, estimates):
            l1, stft = self._loss(estimate[:, ids], target)
            l1_sum = l1_sum + weight / sum(weights) * l1
            stft_sum = stft_sum + weight / sum(weights) * stft
        total = l1_sum + self.multi_stft_resolution_loss_weight * stft_sum
        return (total, (l1_sum, stft_sum)) if return_loss_breakdown else total

    def _loss(self, estimate, target):
        """Waveform L1 and multi-resolution complex STFT L1, as in the MSST RoFormers."""
        estimate, target = estimate.float(), target.float()
        stft_loss = 0.
        for size in self.multi_stft_resolutions_window_sizes:
            kwargs = dict(n_fft=max(size, 2048), hop_length=self.multi_stft_hop_size, win_length=size,
                          window=torch.hann_window(size, device=estimate.device), return_complex=True)
            stft_loss = stft_loss + F.l1_loss(torch.stft(estimate.flatten(0, 2), **kwargs),
                                              torch.stft(target.flatten(0, 2), **kwargs))
        return F.l1_loss(estimate, target), stft_loss
