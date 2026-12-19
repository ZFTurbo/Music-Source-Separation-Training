# From https://github.com/orenegaillard/DR-RoFormer (MIT licence, Orène Gaillard). DESIGN.md, notes/ and tools/
# mentioned below refer to that repository.
# DR-RoFormer (Dual-Rate RoFormer): a 2-stem vocals / instrumental separator.
# Original code for this project (MIT licence). Architecture and evidence: DESIGN.md.
#
#   wave -> std-normalise -> STFT (fp32) -> tokenizer (SFC-CA, or mel band-split) [B,K,T,Df]
#        -> fine pre-block @100 fps (conv mixer, time layer, band layer)  -- skip --+
#        -> patch xP along time -> body @100/P fps (L x [time layer, band layer]) |
#        -> un-patch -> gated fusion with the skip  <-----------------------------+
#        -> fine post-block -> de-tokenizer -> complex vocals mask (fp32)
#        -> V = M * X (+ optional bounded additive residual) -> iSTFT -> vocals
#   instrumental = mixture - vocals (exact mixture consistency).
#
# MSST interface (models/bs_roformer/mel_band_roformer.py): forward(raw_audio, target=None,
# active_stem_ids=None, return_loss_breakdown=False). Without target it returns separated audio
# ([B, C, L] for one stem, [B, N, C, L] otherwise); with a target it returns the training loss
# (L1 waveform + multi-resolution complex-STFT L1), so it can be listed in INTERNAL_LOSS_MODELS.
from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .bands import mel_band_ranges, mel_filterbank, ranges_from_sizes
from .layers import GatedFusion, GeluFFN, SelfAttention, SwiGLU, TemporalConvMixer, TransformerLayer, scale_residual_outputs
from .tokenizers import BandMaskHeads, BandSplitEncoder, SFCDecoder, SFCEncoder


class DRRoFormer(nn.Module):
    def __init__(
        self,
        # audio / STFT
        stereo: bool = True,
        num_stems: int = 1,
        return_instrumental: bool = False,
        sample_rate: int = 44100,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 441,
        stft_win_length: int = 2048,
        input_norm: str = "std",               # "std" | "none"
        zero_dc: bool = False,                 # zero the DC bin of the estimate (BS-RoFormer's zero_dc)
        # tokenizer
        num_bands: int = 60,
        tokenizer: str = "sfc",                # "sfc" | "mel_bandsplit" (ablation B1) | "bs_bandsplit" (BS-RoFormer's)
        freqs_per_bands: Optional[Sequence[int]] = None,   # band sizes in bins (sum = bins): bs_bandsplit's bands, or
                                               # with sfc the band prior's layout instead of the mel one (BS-RoFormer's
                                               # sizes give finer lows: 6 bands < 250 Hz vs 4, 19 in 250-1000 Hz vs 14;
                                               # error analysis 2026-12-13: DR misses most vocal energy below 1 kHz)
        sfc_dim: int = 64,
        sfc_heads: int = 4,
        sfc_chunk_frames: int = 64,
        sfc_attn: str = "manual",              # manual | sdpa | auto (sdpa on CUDA): same math; sdpa never stores the logits
        band_head_mult: int = 4,
        # fine path
        fine_dim: int = 256,
        fine_heads: int = 4,
        fine_conv_kernel: int = 7,             # 0 disables the temporal conv mixer
        fine_time_attn: bool = True,           # ablation B4
        # body
        body_dim: int = 512,
        body_depth: int = 13,
        body_heads: int = 8,
        dim_head: int = 64,
        patch: int = 4,                        # ablation B2
        fusion: str = "geglu",                 # "geglu" | "add" | "none"   (ablation B3)
        body_ffn_conv_kernel: int = 0,         # >0: depthwise conv inside body FFNs (ablation B5)
        body_ffn: str = "swiglu",              # swiglu | gelu (4x GELU MLP with biases, as in BS-RoFormer)
        body_attn_gates: bool = False,         # per-head sigmoid output gates, as in BS-RoFormer
                                               # (gelu + gates: the body layers match BS-RoFormer's, so its
                                               #  weights can load: tools/transplant_bsroformer.py)
        time_pos: str = "rope",                # "rope" | "none" on the time axis (ablation B6)
        qk_norm: bool = False,                 # fp16 safety switch, off by default
        # candidate-C switches (off in B)
        registers: int = 0,
        body_time_experts: int = 1,
        additive_residual: bool = False,
        passes: int = 1,
        pass_loss_weights: Optional[Sequence[float]] = None,
        # kernels / regularisation / memory
        attn_backend: str = "auto",            # auto | flash | efficient | math | cudnn | math_fp32
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        use_torch_checkpoint: bool = False,
        # grow_init: every residual branch (fine path, fusion, body) starts at zero and patch_in / patch_out at the
        # identity, so the model is exactly its tokenizer + body + head at step 0. With bs_bandsplit, patch 1,
        # fine_dim = body_dim and tools/transplant_bsroformer.py, that is BS-RoFormer itself: training starts at
        # the source model's quality and the extra parts grow from zero (configs/probe/*viperx_grow*).
        grow_init: bool = False,
        # loss (same form as MSST Mel-Band RoFormer)
        multi_stft_resolution_loss_weight: float = 1.0,
        multi_stft_resolutions_window_sizes: Sequence[int] = (4096, 2048, 1024, 512, 256),
        multi_stft_hop_size: int = 147,
        multi_stft_normalized: bool = False,
        silence_loss_weight: float = 0.0,
        # fine-tune variants (MSST BleedFullPenaltyLoss, re-implemented): 0 in the balanced model
        fullness_penalty_weight: float = 0.0,
        bleedless_penalty_weight: float = 0.0,
        penalty_n_fft: int = 4096,
        penalty_hop: int = 1024,
        penalty_n_mels: int = 512,
        **unused,
    ):
        super().__init__()
        if unused:
            warnings.warn(f"DRRoFormer: ignoring unknown config keys {sorted(unused)}")
        self.audio_channels = 2 if stereo else 1
        self.num_stems, self.return_instrumental = num_stems, return_instrumental
        self.n_fft, self.hop, self.win = stft_n_fft, stft_hop_length, stft_win_length
        self.n_bins = stft_n_fft // 2 + 1
        self.input_norm = input_norm
        self.patch, self.passes = patch, passes
        self.use_ckpt = use_torch_checkpoint
        self.additive_residual = additive_residual
        self.registers, self.body_time_experts = registers, body_time_experts
        self.mr_weight = multi_stft_resolution_loss_weight
        self.mr_windows = tuple(multi_stft_resolutions_window_sizes)
        self.mr_hop, self.mr_normalized = multi_stft_hop_size, multi_stft_normalized
        self.silence_loss_weight = silence_loss_weight
        self.full_w, self.bleed_w = fullness_penalty_weight, bleedless_penalty_weight
        self.pen_fft, self.pen_hop = penalty_n_fft, penalty_hop
        if fullness_penalty_weight > 0 or bleedless_penalty_weight > 0:
            self.register_buffer("pen_mel", mel_filterbank(sample_rate, penalty_n_fft, penalty_n_mels), persistent=False)
        self.pass_loss_weights = (list(pass_loss_weights) if pass_loss_weights is not None
                                  else [float(i + 1) for i in range(passes)])
        self.register_buffer("window", torch.hann_window(stft_win_length), persistent=False)

        C = self.audio_channels
        self.zero_dc = zero_dc
        if tokenizer == "bs_bandsplit":
            if freqs_per_bands is None:
                raise ValueError("tokenizer bs_bandsplit needs freqs_per_bands (BS-RoFormer's band sizes)")
            ranges = ranges_from_sizes(freqs_per_bands, self.n_bins)
        elif freqs_per_bands is not None:             # sfc / mel_bandsplit with an explicit layout (num_bands unused)
            ranges = ranges_from_sizes(freqs_per_bands, self.n_bins)
        else:
            ranges = mel_band_ranges(num_bands, sample_rate, stft_n_fft)
        self.num_bands = len(ranges)
        in_ch = 2 * C * (2 if passes > 1 else 1)      # pass>1 also sees the current vocal estimate
        mask_ch = num_stems * 2 * C * (2 if additive_residual else 1)
        if tokenizer == "sfc":
            self.encoder = SFCEncoder(in_ch, ranges, self.n_bins, sfc_dim, sfc_heads, fine_dim, sfc_chunk_frames,
                                      attn_impl=sfc_attn)
            self.decoder = SFCDecoder(fine_dim, ranges, self.n_bins, mask_ch, sfc_dim, sfc_heads, sfc_chunk_frames,
                                      attn_impl=sfc_attn)
        elif tokenizer == "mel_bandsplit":
            self.encoder = BandSplitEncoder(ranges, in_ch, fine_dim)
            self.decoder = BandMaskHeads(ranges, fine_dim, mask_ch, self.n_bins, band_head_mult)
        elif tokenizer == "bs_bandsplit":
            if passes > 1 or additive_residual:
                raise ValueError("bs_bandsplit supports neither passes > 1 nor additive_residual")
            self.encoder = BandSplitEncoder(ranges, in_ch, fine_dim, norm="l2")
            self.decoder = BandMaskHeads(ranges, fine_dim, mask_ch, self.n_bins, band_head_mult, final_norm=True)
        else:
            raise ValueError(f"unknown tokenizer {tokenizer}")
        for m in (self.encoder, self.decoder):
            if hasattr(m, "use_ckpt"):
                m.use_ckpt = use_torch_checkpoint
        if passes > 1:
            self.pass_emb = nn.Parameter(torch.zeros(passes, fine_dim))

        rope_t = time_pos == "rope"
        common = dict(dim_head=dim_head, backend=attn_backend, attn_dropout=attn_dropout,
                      ff_dropout=ff_dropout, qk_norm=qk_norm)
        self.fine_mixer = TemporalConvMixer(fine_dim, fine_conv_kernel) if fine_conv_kernel > 0 else None
        self.fine_pre_time = TransformerLayer(fine_dim, fine_heads, rope=rope_t, **common) if fine_time_attn else None
        self.fine_pre_band = TransformerLayer(fine_dim, fine_heads, rope=True, **common)
        self.patch_in = nn.Linear(patch * fine_dim, body_dim)
        body_kw = dict(attn_gates=body_attn_gates, ffn=body_ffn)
        self.body_time = nn.ModuleList([
            TransformerLayer(body_dim, body_heads, rope=rope_t, n_unrotated=registers,
                             ffn_conv_kernel=body_ffn_conv_kernel, n_experts=body_time_experts, **common, **body_kw)
            for _ in range(body_depth)])
        self.body_band = nn.ModuleList([
            TransformerLayer(body_dim, body_heads, rope=True, ffn_conv_kernel=0, **common, **body_kw)
            for _ in range(body_depth)])
        if registers:
            self.register_tokens = nn.Parameter(torch.randn(registers, body_dim) * 0.02)
        self.patch_out = nn.Linear(body_dim, patch * fine_dim)
        self.fusion = GatedFusion(fine_dim, fusion)
        self.fine_post_time = TransformerLayer(fine_dim, fine_heads, rope=rope_t, **common) if fine_time_attn else None
        self.fine_post_band = TransformerLayer(fine_dim, fine_heads, rope=True, **common)
        if additive_residual:
            self.residual_alpha = nn.Parameter(torch.zeros(1))     # alpha = 0.5 * sigmoid(eta)

        n_res_layers = 2 * body_depth + 4
        scale_residual_outputs(self, n_res_layers)
        if grow_init:
            if patch != 1 or fine_dim != body_dim:
                raise ValueError("grow_init needs patch 1 and fine_dim == body_dim (patch_in / patch_out = identity)")
            with torch.no_grad():
                for name, m in self.named_modules():
                    if name.startswith(("encoder.", "decoder.")):      # the tokenizer / head are not residual branches
                        continue
                    if isinstance(m, SelfAttention):
                        m.to_out.weight.zero_()
                    elif isinstance(m, (SwiGLU, GeluFFN)):
                        m.w_out.weight.zero_()
                        if m.w_out.bias is not None:
                            m.w_out.bias.zero_()
                if fusion == "geglu":
                    self.fusion.w_o.weight.zero_()
                for lin in (self.patch_in, self.patch_out):
                    lin.weight.copy_(torch.eye(body_dim))
                    lin.bias.zero_()
        if additive_residual:   # residual branch starts at zero (pure masking at init, SEAL 2610.07047)
            out = self.decoder.conv_out if hasattr(self.decoder, "conv_out") else None
            if out is not None:
                half = mask_ch // 2
                nn.init.zeros_(out.weight[half:])
                nn.init.zeros_(out.bias[half:])

    # ------------------------------------------------------------------------------------------
    def _ck(self, fn, *args):
        if self.use_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _stft(self, x: torch.Tensor) -> torch.Tensor:                 # [N, L] -> [N, F, T] complex
        return torch.stft(x, self.n_fft, self.hop, self.win, window=self.window.to(x.device),
                          center=True, return_complex=True)

    def _istft(self, X: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(X, self.n_fft, self.hop, self.win, window=self.window.to(X.device),
                           center=True, length=length)

    def _time_layer(self, layer, x):                                    # x: [B, K, T, D]
        B, K, T, D = x.shape
        return self._ck(layer, x.reshape(B * K, T, D)).reshape(B, K, T, D)

    def _band_layer(self, layer, x):
        B, K, T, D = x.shape
        y = self._ck(layer, x.transpose(1, 2).reshape(B * T, K, D))
        return y.reshape(B, T, K, D).transpose(1, 2)

    def _body(self, y: torch.Tensor) -> torch.Tensor:                   # [B, K, Tb, Db]
        B, K, Tb, D = y.shape
        groups = None
        if self.body_time_experts > 1:
            E = self.body_time_experts
            band_group = torch.arange(K, device=y.device) * E // K
            row_group = band_group.repeat(B)                                # rows are (b, k) band-major
            groups = [torch.nonzero(row_group == e, as_tuple=True)[0] for e in range(E)]
        reg = None
        if self.registers:
            reg = self.register_tokens.to(y.dtype).unsqueeze(0).expand(B * K, -1, -1)
        for t_layer, b_layer in zip(self.body_time, self.body_band):
            seq = y.reshape(B * K, Tb, D)
            if reg is not None:
                seq = torch.cat((reg.to(seq.dtype), seq), dim=1)
            if groups is None:
                seq = self._ck(t_layer, seq)
            else:
                seq = self._ck(lambda s, l=t_layer: l(s, groups), seq)
            if reg is not None:
                reg, seq = seq[:, :self.registers], seq[:, self.registers:]
            y = seq.reshape(B, K, Tb, D)
            y = self._band_layer(b_layer, y)
        return y

    def _separate(self, xin: torch.Tensor, p: int) -> torch.Tensor:
        """xin: [B, C_in, F, T] scaled spectra -> mask channels [B, mask_ch, F, T] (fp32)."""
        if isinstance(self.encoder, BandSplitEncoder):
            tok = self._ck(self.encoder, xin)
        else:
            tok = self.encoder(xin)                                      # [B, K, T, Df] (SFC chunks internally)
        if self.passes > 1:
            tok = tok + self.pass_emb[p].to(tok.dtype)
        B, K, T, Df = tok.shape
        x = tok
        if self.fine_mixer is not None:
            x = self._time_layer(self.fine_mixer, x)
        if self.fine_pre_time is not None:
            x = self._time_layer(self.fine_pre_time, x)
        x = self._band_layer(self.fine_pre_band, x)
        skip = x
        P = self.patch
        Tp = math.ceil(T / P) * P
        if Tp != T:
            x = F.pad(x, (0, 0, 0, Tp - T))
        y = self.patch_in(x.reshape(B, K, Tp // P, P * Df))
        y = self._body(y)
        y = self.patch_out(y).reshape(B, K, Tp, Df)[:, :, :T]
        x = self._ck(self.fusion, skip, y)
        if self.fine_post_time is not None:
            x = self._time_layer(self.fine_post_time, x)
        x = self._band_layer(self.fine_post_band, x)
        if isinstance(self.decoder, BandMaskHeads):
            return self._ck(self.decoder, x)
        return self.decoder(x)

    # ------------------------------------------------------------------------------------------
    def forward(self, raw_audio: torch.Tensor, target: Optional[torch.Tensor] = None,
                active_stem_ids=None, return_loss_breakdown: bool = False):
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(1)
        B, C, L = raw_audio.shape
        assert C == self.audio_channels, f"expected {self.audio_channels} channels, got {C}"
        n, dev = self.num_stems, raw_audio.device.type

        with torch.autocast(device_type=dev, enabled=False):
            x = raw_audio.float()
            if self.input_norm == "std":
                scale = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
            else:
                scale = torch.ones(B, 1, 1, device=x.device)
            X = self._stft((x / scale).reshape(B * C, L))                 # [B*C, F, T]
            Fb, T = X.shape[-2:]
            X = X.reshape(B, C, Fb, T)
            spec_scale = 1.0 / math.sqrt(self.n_fft)                      # keeps network inputs small (fp16)
            xr = torch.view_as_real(X).permute(0, 1, 4, 2, 3).reshape(B, 2 * C, Fb, T) * spec_scale
            if self.additive_residual:
                local = F.avg_pool2d((X.abs() ** 2).reshape(B, C, Fb, T), 3, stride=1, padding=1,
                                     count_include_pad=False).sqrt().unsqueeze(1)     # [B, 1, C, F, T]

        outs = []
        est = X.unsqueeze(1) / 2 if self.passes > 1 else None              # MIMO-style init: x / 2
        for p in range(self.passes):
            xin = xr
            if self.passes > 1:
                er = torch.view_as_real(est[:, 0]).permute(0, 1, 4, 2, 3).reshape(B, 2 * C, Fb, T)
                xin = torch.cat((xr, er * spec_scale), dim=1)
            mask = self._separate(xin, p)                                  # [B, mask_ch, F, T] fp32
            with torch.autocast(device_type=dev, enabled=False):
                mask = mask.float()
                if self.additive_residual:
                    m_raw, r_raw = mask.chunk(2, dim=1)
                else:
                    m_raw = mask
                M = torch.view_as_complex(m_raw.reshape(B, n, C, 2, Fb, T).permute(0, 1, 2, 4, 5, 3).contiguous())
                V = M * X.unsqueeze(1)                                       # [B, n, C, F, T]
                if self.additive_residual:
                    alpha = 0.5 * torch.sigmoid(self.residual_alpha.float())
                    r = torch.tanh(r_raw.reshape(B, n, C, 2, Fb, T).permute(0, 1, 2, 4, 5, 3).contiguous())
                    V = V + torch.view_as_complex(r) * (alpha * local)
                if self.zero_dc:
                    V = torch.cat((torch.zeros_like(V[..., :1, :]), V[..., 1:, :]), dim=-2)
                est = V
                v = self._istft(V.reshape(B * n * C, Fb, T), L).reshape(B, n, C, L) * scale.unsqueeze(1)
            outs.append(v)

        v = outs[-1]
        if target is None:
            if self.return_instrumental:
                inst = raw_audio.float().unsqueeze(1) - v.sum(dim=1, keepdim=True)
                return torch.cat((v, inst), dim=1)                          # [B, n+1, C, L]
            return v[:, 0] if n == 1 else v

        return self._loss(outs, target, raw_audio, return_loss_breakdown)

    # ------------------------------------------------------------------------------------------
    def _bleed_full_penalties(self, est: torch.Tensor, ref: torch.Tensor):
        """Differentiable versions of MSST's fullness / bleedless metrics (utils/losses.py
        BleedFullPenaltyLoss): mel spectrogram (n_fft 4096, hop 1024, 512 mels) in dB, floor at
        max - 80 dB; fullness penalises ref > est, bleedless penalises est > ref; mean over the
        non-zero penalty elements."""
        win = torch.hann_window(self.pen_fft, device=est.device)

        def mel_db(x):
            S = torch.stft(x.reshape(-1, x.shape[-1]), self.pen_fft, self.pen_hop, window=win,
                           return_complex=True, pad_mode="constant").abs()
            M = torch.matmul(self.pen_mel.to(S.device), S)
            db = 20.0 * torch.log10(M.clamp_min(1e-10))
            return torch.maximum(db, db.amax(dim=(-2, -1), keepdim=True) - 80.0)

        d = mel_db(est) - mel_db(ref)
        full, bleed = torch.relu(-d), torch.relu(d)
        full = full.sum() / torch.count_nonzero(full).clamp(min=1)
        bleed = bleed.sum() / torch.count_nonzero(bleed).clamp(min=1)
        return full, bleed

    def _loss(self, outs, target, raw_audio, return_breakdown):
        if target.ndim == 3:                                   # [B, C, L] -> [B, 1, C, L]
            target = target.unsqueeze(1)
        n = self.num_stems
        if self.return_instrumental and target.shape[1] == n + 1:
            target = target[:, :n]                             # instrumental loss is redundant (exact residual)
        target = target[:, :n].float()
        dev = raw_audio.device.type
        total, l1_sum, mr_sum = 0.0, 0.0, 0.0
        wsum = sum(self.pass_loss_weights)
        with torch.autocast(device_type=dev, enabled=False):
            for w, v in zip(self.pass_loss_weights, outs):
                v = v.float()
                tgt = target[..., :v.shape[-1]]
                l1 = F.l1_loss(v, tgt)
                mr = 0.0
                for ws in self.mr_windows:
                    kw = dict(n_fft=max(ws, self.n_fft), win_length=ws, hop_length=self.mr_hop,
                              window=torch.hann_window(ws, device=v.device), normalized=self.mr_normalized,
                              return_complex=True)
                    Yh = torch.stft(v.reshape(-1, v.shape[-1]), **kw)
                    Y = torch.stft(tgt.reshape(-1, tgt.shape[-1]), **kw)
                    mr = mr + F.l1_loss(Yh, Y)      # complex L1, as in MSST's RoFormers
                loss = l1 + self.mr_weight * mr
                if self.silence_loss_weight > 0:
                    # zero-reference term (2602.08671): push the estimate to silence when the target is silent
                    e_t = tgt.pow(2).mean(dim=(1, 2, 3))
                    e_x = raw_audio.float().pow(2).mean(dim=(1, 2)) + 1e-8
                    silent = (e_t < 1e-5 * e_x).float()
                    e_v = v.pow(2).mean(dim=(1, 2, 3))
                    loss = loss + self.silence_loss_weight * (silent * torch.log10(1 + e_v / (1e-3 * e_x))).mean()
                if self.full_w > 0 or self.bleed_w > 0:
                    full_p, bleed_p = self._bleed_full_penalties(v, tgt)
                    loss = loss + self.full_w * full_p + self.bleed_w * bleed_p
                total = total + (w / wsum) * loss
                l1_sum, mr_sum = l1, mr
        if return_breakdown:
            return total, (l1_sum, mr_sum)
        return total
