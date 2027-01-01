"""
SC-Former Fission: SC-Former (`sc_former`) conditioned on frozen PupuM2D embeddings, the way
Stem Fission (arXiv:2612.27694) conditions its Mel-Band RoFormer. Not from the paper: the backbone
is SC-Former, only the conditioning is taken from Stem Fission.

  mixture (B, 2, N) 44.1 kHz
   |-- SC-Former STFT (n_fft 4096, hop 1024 -> 43 Hz) --> first_conv --> SD encoder
   |       --> separation net: dual-path layers, even ones on frames (C ch, T frames),
   |           odd ones on the RFFT over time (2C ch, T/2+1 bins) --> per-source decoders --> masks
   |-- frozen PupuM2D-Huge --> 33 hidden states, 8 bands x 128 ch, 25 Hz -> STFT frames, LayerNorm
   '-- num_dplayer + 1 gated adapters: one before each dual-path layer and one after the net,
       output broadcast to all frequency positions. Before an odd layer the adapter output goes
       through the same RFFT as the features (it is linear, so this equals adding it in time).

Optional MIMO refinement (num_passes > 1) follows Ikemiya et al. (arXiv:2609.07226,
https://github.com/SonyResearch/mimo-audio-separation). The network gets estimates of all K sources instead of
the mixture, starting from mixture / K, and returns better ones:
  s_k = sum_j mask_kj * s_j,  then  s_k += (mixture - sum_j s_j) / K  after every pass.
With one source, the rest of the mixture is the second one (K = 2). The estimates add up to the mixture, so
the input layer and the masks of SC-Former are kept and MIMO only adds their difference between the inputs j.

All new parameters start at zero, so the model reproduces a plain SC-Former at init and a trained
`sc_former` checkpoint can be fine-tuned with conditioning (missing keys are the new modules).
"""
import math
from functools import partial
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from models.sc_former.sc_former import SCFormer, SUlayer, autocast_disabled, complex_l1_loss
from models.stem_fission_unofficial.pupum2d_features import get_feature_extractor, align_to_frames, encoder_dims
from models.stem_fission_unofficial.stem_fission_unofficial import CondAdapter


class SCFormerFission(SCFormer):
    def __init__(
            self,
            *,
            sample_rate: int = 44100,
            # PupuM2D conditioning
            use_conditioning: bool = True,
            pupum2d_checkpoint: Optional[str] = None,
            pupum2d_branch: str = 'student',
            pupum2d_model_overrides: Optional[dict] = None,
            pupum2d_preprocess_overrides: Optional[dict] = None,
            pupum2d_weights_dtype: str = 'bfloat16',
            pupum2d_device: Optional[str] = None,
            cond_pool_channels: int = 128,
            adapter_hidden: int = 256,
            adapter_kernel: int = 3,
            # MIMO refinement
            num_passes: int = 1,
            inference_passes: Optional[int] = None,
            pass_loss_weights: Optional[Sequence[float]] = None,
            detach_passes: bool = True,  # no gradient from a pass to the previous ones
            residual_source: Optional[bool] = None,  # mixture minus `sources` as one more source; None: if 1 source
            **sc_former_kwargs,
    ):
        super().__init__(**sc_former_kwargs)
        self.sample_rate = sample_rate
        self.use_torch_checkpoint = self.separation_net.use_torch_checkpoint
        width = self.dims[-1]

        # conditioning
        self.use_conditioning = use_conditioning
        self.pupum2d_checkpoint = pupum2d_checkpoint
        self.pupum2d_branch = pupum2d_branch
        self.pupum2d_model_overrides = dict(pupum2d_model_overrides or {})
        self.pupum2d_preprocess_overrides = dict(pupum2d_preprocess_overrides or {})
        self.pupum2d_weights_dtype = getattr(torch, pupum2d_weights_dtype)
        self.pupum2d_device = pupum2d_device
        self.cond_pool_channels = cond_pool_channels
        if use_conditioning:
            num_states, cond_dim = encoder_dims(pupum2d_checkpoint, self.pupum2d_model_overrides,
                                                self.pupum2d_preprocess_overrides, cond_pool_channels)
            self.adapters = nn.ModuleList([
                CondAdapter(num_states, cond_dim, width, adapter_hidden, adapter_kernel)
                for _ in range(self.separation_net.num_layers + 1)
            ])

        # MIMO refinement (zero-initialised)
        self.num_passes = num_passes
        self.inference_passes = inference_passes
        w = list(pass_loss_weights) if pass_loss_weights else list(range(1, num_passes + 1))
        assert len(w) == num_passes, 'pass_loss_weights must have num_passes entries'
        self.pass_loss_weights = w
        self.detach_passes = detach_passes
        self.residual_source = len(self.sources) == 1 if residual_source is None else residual_source
        self.num_estimates = len(self.sources) + int(self.residual_source)  # K
        if num_passes > 1:
            if self.num_estimates < 2:
                raise ValueError('MIMO refinement needs at least 2 sources, set residual_source: true')
            self.pass_emb = nn.Parameter(torch.zeros(num_passes * self.dims[0]))  # flat -> AdamW under Muon
            # with first_conv: one input layer that sees every estimate
            self.feedback_conv = nn.Conv2d(self.num_estimates * self.audio_channels * 2, self.dims[0], 1, bias=False)
            # with the last layer of every decoder: masks of this source (and of the residual) for every estimate
            self.mask_rows = 1 + int(self.residual_source)
            mask_channels = self.mask_rows * self.num_estimates * self.audio_channels * 4
            self.mimo_masks = nn.ModuleDict({source: SUlayer(self.dims[1], mask_channels, self.band_configs)
                                             for source in self.sources})
            for parameter in [*self.feedback_conv.parameters(), *self.mimo_masks.parameters()]:
                nn.init.zeros_(parameter)

    # ------------------------------------------------------------------ helpers
    def _ckpt(self, fn, *args):
        if self.use_torch_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    @staticmethod
    def _decode_level(fusion_layer, su_layers, lengths, original_lengths, y, skip):
        y = fusion_layer(y, skip)
        return [su_layer(y, lengths, original_lengths) for su_layer in su_layers]

    def _frame_time_offset(self) -> float:
        """Centre of STFT frame 0 in seconds: the signal is left-padded by nfft - hop, center=False."""
        return (self.hop_length - self.nfft / 2) / self.sample_rate

    @torch.compiler.disable
    def _conditioning(self, raw_audio, n_frames):
        out_device = raw_audio.device
        enc_device = torch.device(self.pupum2d_device) if self.pupum2d_device else out_device
        enc = get_feature_extractor(self.pupum2d_checkpoint, enc_device, self.pupum2d_branch,
                                    self.pupum2d_model_overrides, self.pupum2d_preprocess_overrides,
                                    dtype=self.pupum2d_weights_dtype if enc_device.type == 'cuda' else torch.float32)
        states, t0 = enc(raw_audio.to(enc_device), self.sample_rate, self.cond_pool_channels, official=True)
        states = align_to_frames(states, t0, enc.frame_rate, n_frames, self.sample_rate / self.hop_length,
                                 t_out0=self._frame_time_offset())
        states = F.layer_norm(states, states.shape[-1:])  # after the interpolation, as in the released Stem Fission
        return states.to(out_device, non_blocking=True)

    @staticmethod
    def _as_feature(add, modulation, dtype):
        """(B, T, C) adapter output -> (B, C, 1, T) on frames, or (B, 2C, 1, T/2+1) after the RFFT
        over time that SC-Former's FeatureConversion applies before odd dual-path layers."""
        x = add.transpose(1, 2).unsqueeze(2)
        if modulation:
            x = torch.fft.rfft(x.float(), dim=3, norm='ortho')
            x = torch.cat([x.real, x.imag], dim=1)
        return x.to(dtype)

    def _separate(self, x, cond_adds):
        net = self.separation_net
        for i in range(net.num_layers):
            if cond_adds is not None:
                x = x + self._as_feature(cond_adds[i], i % 2 == 1, x.dtype)
            x = self._ckpt(net.dp_modules[i], x)
            x = self._ckpt(net.feature_conversion[i], x)
        if cond_adds is not None:
            x = x + self._as_feature(cond_adds[-1], net.num_layers % 2 == 1, x.dtype)
        return x

    def _decode(self, h, source, skips, lengths, original_lengths, mimo):
        """SC-Former mask of `source` (B, C*2, F, T), and with MIMO also the mask differences (B, rows*K*C*2, F, T)."""
        outputs = [h]
        for level, (fusion_layer, su_layer) in enumerate(self.decoders[source]):
            depth = len(skips) - 1 - level
            su_layers = [su_layer]
            if mimo and depth == 0:
                su_layers.append(self.mimo_masks[source])
            outputs = self._ckpt(partial(self._decode_level, fusion_layer, su_layers, lengths[depth],
                                         original_lengths[depth]), outputs[0], skips[depth])
        return [F.glu(y, dim=1) for y in outputs]

    def _complex_masks(self, mask, *shape):
        """(B, prod(shape)*C*2, F, T) -> complex (B, *shape, C, F, T)"""
        mask = mask.float().unflatten(1, (*shape, self.audio_channels, 2)).movedim(-3, -1)
        return torch.view_as_complex(mask.contiguous())

    def _mix_estimates(self, spec, est, masks):
        """One MIMO step: complex mixture (B, C, F, T) and estimates (B, K, C, F, T) -> new estimates.
        sum_j mask_kj * est_j with mask_kj = mask_k + difference_kj, where sum_j est_j is the mixture."""
        new, rest = [], spec
        for mask, difference in masks:
            direct = self._complex_masks(mask) * spec
            rows = (self._complex_masks(difference, self.mask_rows, self.num_estimates) * est.unsqueeze(1)).sum(2)
            new.append(direct + rows[:, 0])
            if self.residual_source:
                rest = rest - direct + rows[:, 1]
        if self.residual_source:
            new.append(rest)
        new = torch.stack(new, dim=1)
        return new + (spec - new.sum(1)).unsqueeze(1) / self.num_estimates  # mixture consistency

    # ------------------------------------------------------------------ forward
    def forward(self, x, target=None, active_stem_ids=None, return_loss_breakdown=False):
        raw_audio = x
        device = x.device
        B, _, L = x.shape
        frames = math.ceil(L / self.hop_length) + self.nfft // self.hop_length - 1
        frames += frames % 2  # the separation net needs an even number of frames for its RFFT

        with autocast_disabled(device):
            spec = self.stft(x, frames)
        mix_in = torch.view_as_real(spec).permute(0, 1, 4, 2, 3).reshape(B, self.audio_channels * 2,
                                                                         spec.shape[2], frames)

        cond_adds = None
        if self.use_conditioning:
            states = self._conditioning(raw_audio, frames)  # (B, L, T, C) float32, no grad
            cond_adds = [adapter(states) for adapter in self.adapters]

        stem_ids = list(range(len(self.sources))) if active_stem_ids is None else list(active_stem_ids)
        passes = self.num_passes if self.training else (self.inference_passes or self.num_passes)

        mimo = self.num_passes > 1
        if mimo:
            est = (spec / self.num_estimates).unsqueeze(1).expand(-1, self.num_estimates, -1, -1, -1)

        recons = []  # audio of `stem_ids` after every pass
        for k in range(passes):
            h = self.first_conv(mix_in)
            if mimo:
                emb = self.pass_emb.view(self.num_passes, -1)[min(k, self.num_passes - 1)]
                h = h + emb.view(1, -1, 1, 1).to(h.dtype)
                h = h + self.feedback_conv(rearrange(torch.view_as_real(est), 'b k c f t r -> b (k c r) f t'))

            skips, lengths, original_lengths = [], [], []
            for sd_layer in self.encoder:  # full-resolution levels: checkpointed too (MIMO keeps every pass)
                h, skip, lens, orig = self._ckpt(sd_layer, h)
                skips.append(skip)
                lengths.append(lens)
                original_lengths.append(orig)

            h = self._separate(h, cond_adds)

            # a MIMO step needs all the sources, also those that are not returned
            masks = [self._decode(h, self.sources[i], skips, lengths, original_lengths, mimo)
                     for i in (range(len(self.sources)) if mimo else stem_ids)]

            with autocast_disabled(device):
                if not mimo:
                    est = torch.stack([self._complex_masks(mask) for mask, in masks], dim=1) * spec.unsqueeze(1)
                    recons.append(self.istft(est, L))
                    continue
                audio = self.istft(self._mix_estimates(spec, est, masks), L)  # (B, K, C, L)
                recons.append(audio[:, stem_ids])
                if k + 1 < passes:
                    audio = audio.detach() if self.detach_passes else audio
                    est = self.stft(audio.flatten(1, 2), frames).unflatten(1, (self.num_estimates, -1))

        if target is None:
            return recons[-1]

        if target.ndim == 2:
            target = rearrange(target, '... t -> ... 1 t')
        target_sel = target[:, stem_ids]

        total, l1_sum, stft_sum = 0., 0., 0.
        wsum = float(sum(self.pass_loss_weights[:passes]))
        for k, recon in enumerate(recons):
            l1, mr = self._loss(recon, target_sel[..., :recon.shape[-1]], device)
            w = self.pass_loss_weights[k] / wsum
            total = total + w * (l1 + self.multi_stft_resolution_loss_weight * mr)
            l1_sum, stft_sum = l1_sum + w * l1, stft_sum + w * mr

        if return_loss_breakdown:
            return total, (l1_sum, stft_sum)
        return total

    def _loss(self, recon, target, device):
        """Same loss as SC-Former: waveform L1 + multi-resolution complex STFT L1."""
        l1 = F.l1_loss(recon, target)
        mr = 0.
        r = rearrange(recon, 'b n s t -> (b n s) t')
        y = rearrange(target, 'b n s t -> (b n s) t')
        for window_size in self.multi_stft_resolutions_window_sizes:
            kw = dict(n_fft=max(window_size, self.multi_stft_n_fft), win_length=window_size, return_complex=True,
                      window=self.multi_stft_window_fn(window_size, device=device), **self.multi_stft_kwargs)
            mr = mr + complex_l1_loss(torch.stft(r, **kw), torch.stft(y, **kw))
        return l1, mr
