"""
Stem Fission: source separation conditioned on pre-learned PupuM2D embeddings.
Re-implementation for Music-Source-Separation-Training (MSST) from the paper
"Stem Fission: Source Separation Using Pre-learned Embeddings" (arXiv:2612.27694).
The authors released no code; details the paper leaves open are marked "ASSUMPTION".

Pipeline (one model per target stem, as in the paper):
  mixture (B, 2, N) 44.1 kHz
   |-- complex STFT (n_fft 2048, hop 441 -> 100 Hz) --> SFC-CA encoder --> band tokens (B, T, 256, 512)
   |-- frozen PupuM2D-Huge --> 33 hidden states, 8 bands x 128 ch, LayerNorm, 25 Hz -> 100 Hz
   |                         --> 9 gated adapters (before stage 1 + after each of 8 stages),
   |                             each with its own per-channel softmax over the 33 layers,
   |                             output broadcast to all 256 band tokens of the frame
   '-- 8 axial RoFormer stages (time attention, band attention; d=512, 8 heads x 64, RoPE)
       --> SFC-CA decoder --> complex mask per bin --> iSTFT
  Optional MIMO refinement (Stage 2/3): `num_passes` passes through the same network; pass k>0
  also sees the previous source estimates through zero-initialised feedback projections and a
  zero-initialised per-pass embedding, so a converged single-pass checkpoint loads unchanged.

Training loss: waveform L1 + multi-resolution complex-STFT L1 (5 scales), averaged over passes
with weights 1:2:3 (paper), computed inside forward() like the other MSST RoFormers.
"""
from functools import partial
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange
from rotary_embedding_torch import RotaryEmbedding

from models.bs_roformer.mel_band_roformer import Transformer
from models.stem_fission_unofficial.sfc import SFCEncoder, SFCDecoder
from models.stem_fission_unofficial.pupum2d_features import get_feature_extractor, align_to_frames, encoder_dims


class CondAdapter(nn.Module):
    """Gated adapter: per-channel softmax over encoder layers -> MLP with depthwise temporal conv
    -> tanh gate initialised at zero (Flamingo/ControlNet style), so training starts from the
    unconditioned separator. ASSUMPTION: the paper names the parts (hidden 512, depthwise kernel 3,
    zero-initialised output gate) but gives no formula."""

    def __init__(self, num_states, cond_dim, out_dim, hidden=512, kernel=3):
        super().__init__()
        self.num_states, self.cond_dim = num_states, cond_dim
        self.layer_logits = nn.Parameter(torch.zeros(num_states * cond_dim))  # flat -> AdamW under Muon split
        self.proj_in = nn.Linear(cond_dim, hidden)
        self.dwconv = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
        self.proj_out = nn.Linear(hidden, out_dim)
        self.gate = nn.Parameter(torch.zeros(out_dim))

    def forward(self, states):  # (B, L, T, C) -> (B, T, out_dim)
        w = self.layer_logits.view(self.num_states, self.cond_dim).softmax(dim=0)
        x = torch.einsum('bltc,lc->btc', states, w.to(states.dtype))
        x = self.proj_in(x)
        x = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        x = self.proj_out(F.silu(x))
        return x * torch.tanh(self.gate).to(x.dtype)


class StemFission(nn.Module):
    def __init__(
            self,
            dim: int = 512,
            *,
            depth: int = 8,
            heads: int = 8,
            dim_head: int = 64,
            ff_mult: int = 4,
            attn_dropout: float = 0.0,
            ff_dropout: float = 0.0,
            flash_attn: bool = True,
            stereo: bool = True,
            num_stems: int = 1,
            sample_rate: int = 44100,
            stft_n_fft: int = 2048,
            stft_hop_length: int = 441,
            stft_win_length: int = 2048,
            stft_normalized: bool = False,
            zero_dc: bool = True,
            # SFC-CA front end / decoder
            sfc_dim: int = 192,
            sfc_num_bands: int = 256,
            sfc_heads: int = 8,
            sfc_ff_mult: int = 4,
            sfc_chunk_rows: int = 256,
            # PupuM2D conditioning
            use_conditioning: bool = True,
            pupum2d_checkpoint: Optional[str] = None,
            pupum2d_branch: str = 'student',
            pupum2d_model_overrides: Optional[dict] = None,
            pupum2d_preprocess_overrides: Optional[dict] = None,
            pupum2d_weights_dtype: str = 'bfloat16',
            pupum2d_device: Optional[str] = None,  # e.g. 'cuda:1' to keep the 0.8B encoder off the training GPU
            cond_pool_channels: int = 128,
            adapter_hidden: int = 512,
            adapter_kernel: int = 3,
            # MIMO refinement
            num_passes: int = 1,
            inference_passes: Optional[int] = None,
            pass_loss_weights: Optional[Sequence[float]] = None,
            detach_passes: bool = True,
            mixture_consistency: bool = True,
            # loss
            multi_stft_resolution_loss_weight: float = 1.0,
            multi_stft_resolutions_window_sizes: Sequence[int] = (4096, 2048, 1024, 512, 256),
            multi_stft_hop_size: int = 147,
            multi_stft_normalized: bool = False,
            use_torch_checkpoint: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.sample_rate = sample_rate
        self.zero_dc = zero_dc
        self.use_torch_checkpoint = use_torch_checkpoint
        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length, win_length=stft_win_length,
                                normalized=stft_normalized)
        self.stft_win_length = stft_win_length
        self.n_freqs = stft_n_fft // 2 + 1
        in_ch = 2 * self.audio_channels

        self.front = SFCEncoder(in_ch, self.n_freqs, sfc_dim, sfc_num_bands, sfc_heads, dim,
                                sample_rate, sfc_ff_mult, sfc_chunk_rows)
        self.back = SFCDecoder(self.n_freqs, in_ch * num_stems, sfc_dim, sfc_num_bands, sfc_heads, dim,
                               sample_rate, sfc_ff_mult, sfc_chunk_rows)

        tkw = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout,
                   ff_dropout=ff_dropout, ff_mult=ff_mult, flash_attn=flash_attn)
        time_rotary = RotaryEmbedding(dim=dim_head)
        band_rotary = RotaryEmbedding(dim=dim_head)
        self.layers = nn.ModuleList([
            nn.ModuleList([Transformer(depth=1, rotary_embed=time_rotary, **tkw),
                           Transformer(depth=1, rotary_embed=band_rotary, **tkw)])
            for _ in range(depth)
        ])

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
                CondAdapter(num_states, cond_dim, dim, adapter_hidden, adapter_kernel) for _ in range(depth + 1)
            ])

        # MIMO
        self.num_passes = num_passes
        self.inference_passes = inference_passes
        self.detach_passes = detach_passes
        self.mixture_consistency = mixture_consistency
        w = list(pass_loss_weights) if pass_loss_weights else list(range(1, num_passes + 1))
        assert len(w) == num_passes, 'pass_loss_weights must have num_passes entries'
        self.pass_loss_weights = w
        if num_passes > 1:
            self.pass_emb = nn.Parameter(torch.zeros(num_passes * dim))
            self.feedback_proj = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_stems)])
            for lin in self.feedback_proj:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

        # loss
        self.multi_stft_resolution_loss_weight = multi_stft_resolution_loss_weight
        self.multi_stft_resolutions_window_sizes = tuple(multi_stft_resolutions_window_sizes)
        self.multi_stft_n_fft = stft_n_fft
        self.multi_stft_kwargs = dict(hop_length=multi_stft_hop_size, normalized=multi_stft_normalized)

    # ------------------------------------------------------------------ helpers
    def _ckpt(self, fn, *args):
        if self.use_torch_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _window(self, device):
        return torch.hann_window(self.stft_win_length, device=device)

    @staticmethod
    def _spec_to_input(spec):
        """complex (B, S, F, T) -> real (B, 2S, T, F)"""
        x = torch.view_as_real(spec)  # B S F T 2
        return rearrange(x, 'b s f t c -> b (s c) t f')

    @torch.compiler.disable
    def _conditioning(self, raw_audio, n_frames):
        out_device = raw_audio.device
        enc_device = torch.device(self.pupum2d_device) if self.pupum2d_device else out_device
        enc = get_feature_extractor(self.pupum2d_checkpoint, enc_device, self.pupum2d_branch,
                                    self.pupum2d_model_overrides, self.pupum2d_preprocess_overrides,
                                    dtype=self.pupum2d_weights_dtype if enc_device.type == 'cuda' else torch.float32)
        states, t0 = enc(raw_audio.to(enc_device), self.sample_rate, self.cond_pool_channels)
        frame_rate_out = self.sample_rate / self.stft_kwargs['hop_length']
        states = align_to_frames(states, t0, enc.frame_rate, n_frames, frame_rate_out)
        return states.to(out_device, non_blocking=True)

    def _stage(self, i, x, add):
        """One axial stage (time attention, band attention) plus the following adapter injection."""
        b = x.shape[0]
        time_tf, band_tf = self.layers[i]
        x = rearrange(x, 'b t q d -> (b q) t d')
        x = self._ckpt(time_tf, x)  # nested: only matters while the outer stage is recomputed
        x = rearrange(x, '(b q) t d -> (b t) q d', b=b)
        x = self._ckpt(band_tf, x)
        x = rearrange(x, '(b t) q d -> b t q d', b=b)
        if add is not None:
            x = x + add.unsqueeze(2)
        return x

    def _core(self, x, cond_adds):
        """x: (B, T, Q, D) band tokens -> same shape after 8 axial stages with adapter injections.
        With use_torch_checkpoint, a whole stage is one checkpoint segment (8 saved inputs, not 16)."""
        if cond_adds is not None:
            x = x + cond_adds[0].unsqueeze(2)
        for i in range(len(self.layers)):
            add = cond_adds[i + 1] if cond_adds is not None else None
            x = self._ckpt(partial(self._stage, i), x, add)
        return x

    def _feedback(self, est):
        """est: complex (B, n, S, F, T) -> (B, T, Q, D) additive feedback (zero at init)."""
        fb = 0.
        for i in range(self.num_stems):
            tokens, _ = self.front(self._spec_to_input(est[:, i]), use_checkpoint=self.use_torch_checkpoint and self.training)
            fb = fb + self.feedback_proj[i](tokens)
        return fb

    # ------------------------------------------------------------------ forward
    def forward(self, raw_audio, target=None, active_stem_ids=None, return_loss_breakdown=False):
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(1)
        b, s, n = raw_audio.shape
        assert s == self.audio_channels, f'expected {self.audio_channels} channels, got {s}'
        device = raw_audio.device
        window = self._window(device)

        spec = torch.stft(raw_audio.reshape(b * s, n), **self.stft_kwargs, window=window, return_complex=True)
        spec = spec.view(b, s, self.n_freqs, -1)  # (B, S, F, T)
        n_frames = spec.shape[-1]

        cond_adds = None
        if self.use_conditioning:
            states = self._conditioning(raw_audio, n_frames)  # (B, L, T, C) float32, no grad
            cond_adds = [adapter(states) for adapter in self.adapters]

        ckpt_front = self.use_torch_checkpoint and self.training
        x0, bin_feats = self.front(self._spec_to_input(spec), use_checkpoint=ckpt_front)

        passes = self.num_passes if self.training else (self.inference_passes or self.num_passes)
        estimates, est = [], None
        for k in range(passes):
            x = x0
            if self.num_passes > 1:
                x = x + self.pass_emb.view(self.num_passes, self.dim)[min(k, self.num_passes - 1)].to(x.dtype)
                if est is not None:
                    x = x + self._feedback(est.detach() if self.detach_passes else est)
            x = self._core(x, cond_adds)
            masks = self.back(x, bin_feats, use_checkpoint=ckpt_front)  # (B, T, F, n*S*2)
            masks = rearrange(masks.float(), 'b t f (n s c) -> b n s f t c', n=self.num_stems, s=s, c=2)
            est = torch.view_as_complex(masks.contiguous()) * spec.unsqueeze(1)
            if self.num_stems > 1 and self.mixture_consistency:
                est = est + (spec.unsqueeze(1) - est.sum(dim=1, keepdim=True)) / self.num_stems
            estimates.append(est)

        stem_ids = list(range(self.num_stems)) if active_stem_ids is None else list(active_stem_ids)

        if target is None:
            audio = self._istft(estimates[-1][:, stem_ids], n, window)
            return audio.squeeze(1) if audio.shape[1] == 1 else audio

        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target[:, stem_ids] if target.shape[1] == self.num_stems else target
        total, l1_sum, stft_sum = 0., 0., 0.
        wsum = float(sum(self.pass_loss_weights[:passes]))
        for k, est_k in enumerate(estimates):
            recon = self._istft(est_k[:, stem_ids], n, window)
            l1, mr = self._loss(recon, target[..., :recon.shape[-1]], device)
            w = self.pass_loss_weights[k] / wsum
            total = total + w * (l1 + self.multi_stft_resolution_loss_weight * mr)
            l1_sum, stft_sum = l1_sum + w * l1, stft_sum + w * mr
        if return_loss_breakdown:
            return total, (l1_sum, stft_sum)
        return total

    def _istft(self, est, length, window):
        """est: complex (B, n, S, F, T) -> (B, n, S, N)"""
        b, ns, s, f, t = est.shape
        est = est.reshape(b * ns * s, f, t)
        if self.zero_dc:
            est = torch.cat([torch.zeros_like(est[:, :1]), est[:, 1:]], dim=1)
        audio = torch.istft(est, **self.stft_kwargs, window=window, length=length)
        return audio.view(b, ns, s, -1)

    def _loss(self, recon, target, device):
        l1 = F.l1_loss(recon, target)
        mr = 0.
        r = rearrange(recon, 'b n s t -> (b n s) t').float()
        y = rearrange(target, 'b n s t -> (b n s) t').float()
        for win in self.multi_stft_resolutions_window_sizes:
            kw = dict(n_fft=max(win, self.multi_stft_n_fft), win_length=win, return_complex=True,
                      window=torch.hann_window(win, device=device), **self.multi_stft_kwargs)
            mr = mr + F.l1_loss(torch.stft(r, **kw), torch.stft(y, **kw))  # complex L1, as in MSST RoFormers
        return l1, mr
