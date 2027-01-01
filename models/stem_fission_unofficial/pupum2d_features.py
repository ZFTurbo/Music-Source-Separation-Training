"""
Frozen PupuM2D feature extractor for Stem Fission conditioning.

What it does (Stem Fission, arXiv:2612.27694, Sec. 3.2):
  mixture (44.1 kHz stereo) -> mono -> 24 kHz -> log-mel (PupuM2D preprocessing)
  -> frozen PupuM2D context encoder (4x16 patches, 25 Hz, 8 frequency patches per frame)
  -> all hidden states (patch embedding + every block = depth + 1 states)
  -> each state average-pooled to `pool_channels` per frequency band (8 x 128 = 1024 channels)
  -> each state layer-normalized (no affine)
  -> linearly interpolated onto the separator STFT frame grid.

The encoder is *not* a registered submodule of the separator: it lives in a per-device cache.
That keeps its ~0.8B frozen parameters out of model.parameters() (optimizer, Muon split),
state_dict() (checkpoints), and the deepcopy that AveragedModel makes for EMA in MSST.

Weights: https://huggingface.co/spellbrush/PupuM2D (MIT). Architecture follows
https://github.com/sizigi/PupuM2D (model/pupujepa.py, train_pupum2d.py::extract_mel_features).
Note: the released checkpoints have no q_norm/k_norm weights although their configs say
qk_norm=true; loading them with qk_norm=False reproduces the published training loss, so
qk_norm is inferred from the checkpoint keys.
"""
import glob
import json
import os
import re
import threading
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Normalization constants hard-coded in PupuM2D train_pupum2d.py::extract_mel_features
PUPUM2D_MEL_MEAN = -4.089994845986366
PUPUM2D_MEL_STD = 2.0242277159094813

_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _load_loose_json(path):
    """args.json in the PupuM2D release has trailing commas; strip them before parsing."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    text = re.sub(r',(\s*[\]}])', r'\1', text)
    return json.loads(text)


class _PatchEmbed(nn.Module):
    """Same parameter names as PupuM2D PatchEmbedRoPE (proj, norm_layer); time-major token order."""

    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm_layer = nn.LayerNorm(embed_dim)

    def forward(self, x):  # x: (B, 1, T_mel, n_mels)
        x = self.proj(x)  # (B, D, T_p, F_p)
        b, d, tp, fp = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, tp * fp, d)  # frequency_first=False
        return self.norm_layer(x), (tp, fp)


class _Encoder(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, mlp_ratio, use_swiglu, qk_norm):
        super().__init__()
        from timm.models.eva import EvaBlock
        self.blocks = nn.ModuleList([
            EvaBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=True,
                     norm_layer=nn.LayerNorm, attn_type='rope', num_prefix_tokens=0, drop_path=0.0,
                     swiglu_mlp=use_swiglu, init_values=None, qk_norm=qk_norm)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)  # used only for official features


class PupuM2DFeatureExtractor(nn.Module):
    def __init__(self, model_cfg: dict, preprocess_cfg: dict, qk_norm: bool = False):
        super().__init__()
        from timm.layers import create_rope_embed
        m, p = model_cfg, preprocess_cfg
        self.embed_dim = m['embed_dim']
        self.depth = m['depth']
        self.patch_size = tuple(m['patch_size'])
        self.patch_embed = _PatchEmbed(self.patch_size, self.embed_dim)
        self.rope_encoder = create_rope_embed(rope_type='cat', dim=self.embed_dim,
                                              num_heads=m['num_heads'], feat_shape=None)
        self.student = _Encoder(self.embed_dim, self.depth, m['num_heads'], m.get('mlp_ratio', 4.0),
                                m.get('use_swiglu', True), qk_norm)
        self.sample_rate = p['sample_rate']
        self.hop = p['hop_size']
        self.n_fft = p['n_fft']
        self.win = p['win_size']
        self.n_mels = p['n_mels']
        self.normalize = p.get('normalize', True)
        assert p.get('flip_ft', True), 'only flip_ft=True (time-major input) is supported'
        import librosa
        mel = librosa.filters.mel(sr=self.sample_rate, n_fft=self.n_fft, n_mels=self.n_mels,
                                  fmin=p.get('fmin', 0), fmax=p.get('fmax', self.sample_rate // 2))
        self.register_buffer('mel_basis', torch.from_numpy(mel).float(), persistent=False)
        self.register_buffer('window', torch.hann_window(self.win), persistent=False)
        self._resamplers = {}

    @property
    def num_states(self):
        return self.depth + 1

    @property
    def num_freq_patches(self):
        return self.n_mels // self.patch_size[1]

    @property
    def frame_rate(self):
        return self.sample_rate / (self.hop * self.patch_size[0])

    # ---------------------------------------------------------------- preprocessing
    def _resample(self, x, sr_in):
        if sr_in == self.sample_rate:
            return x
        import torchaudio
        key = (sr_in, x.device)
        if key not in self._resamplers:
            self._resamplers[key] = torchaudio.transforms.Resample(sr_in, self.sample_rate).to(x.device)
        return self._resamplers[key](x)

    def log_mel(self, y):
        """Exact copy of PupuM2D extract_mel_features (center=False with (n_fft-hop)/2 reflect pad)."""
        pad = (self.n_fft - self.hop) // 2
        y = F.pad(y.unsqueeze(1), (pad, pad), mode='reflect').squeeze(1)
        spec = torch.stft(y, self.n_fft, hop_length=self.hop, win_length=self.win, window=self.window,
                          center=False, normalized=False, onesided=True, return_complex=True)
        spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
        spec = torch.matmul(self.mel_basis, spec)
        spec = torch.log(torch.clamp(spec, min=1e-5))
        if self.normalize:
            spec = (spec - PUPUM2D_MEL_MEAN) / (PUPUM2D_MEL_STD + 1e-8)
        return spec.transpose(-2, -1).unsqueeze(1)  # (B, 1, T_mel, n_mels)

    # ---------------------------------------------------------------- features
    @torch.no_grad()
    def forward(self, audio: torch.Tensor, sr_in: int, pool_channels: int = 128,
                autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
                official: bool = False) -> Tuple[torch.Tensor, float]:
        """
        audio: (B, C, N) or (B, N) at sr_in.
        Returns hidden states (B, depth+1, T_p, F_p * pool_channels) in float32, layer-normalized,
        on the native 25 Hz patch grid, plus the time (s) of the centre of patch 0.
        official=True follows the released Stem Fission code (models/stem_fission/encoder.py): the last state goes
        through the final norm of the encoder, and the states are NOT layer-normalized here, the caller does it
        after the interpolation.
        """
        # Training and demix call the model under autocast: without this the resampler (conv1d) and the mel filters
        # (matmul) run in fp16 / bf16 and add rounding noise to the log-mel. Only the transformer below uses autocast
        with torch.autocast(device_type=audio.device.type, enabled=False):
            if audio.ndim == 3:
                audio = audio.float().mean(1)
            audio = self._resample(audio.float(), sr_in)
            mult = self.hop * self.patch_size[0]
            n = audio.shape[-1]
            if n % mult:
                audio = F.pad(audio, (0, mult - n % mult))
            mel = self.log_mel(audio)

        b = mel.shape[0]
        with torch.autocast(device_type=mel.device.type, dtype=autocast_dtype,
                            enabled=autocast_dtype is not None and mel.device.type == 'cuda'):
            x, (tp, fp) = self.patch_embed(mel)
            rope = self.rope_encoder.get_embed((tp, fp)).to(x.device)[None, None]
            states = [x]
            for blk in self.student.blocks:
                x = blk(x, rope=rope)
                states.append(x)
            if official:
                states[-1] = self.student.norm(x)

        assert self.embed_dim % pool_channels == 0, 'embed_dim must be divisible by pool_channels'
        pooled = []
        for h in states:
            h = h.float().view(b, tp, fp, pool_channels, self.embed_dim // pool_channels).mean(-1)
            h = h.reshape(b, tp, fp * pool_channels)
            pooled.append(h if official else F.layer_norm(h, (h.shape[-1],)))
        # patch t covers mel frames 4t..4t+3; mel frame i is centred at (i*hop + hop/2) samples
        t0 = (self.patch_size[0] / 2) * self.hop / self.sample_rate
        if official:
            t0 -= 0.5 / self.sample_rate  # the released code counts to the middle of samples 0..959
        return torch.stack(pooled, dim=1), t0


def align_to_frames(feats: torch.Tensor, t0: float, frame_rate_in: float, n_frames: int,
                    frame_rate_out: float, t_out0: float = 0.0) -> torch.Tensor:
    """Linear interpolation (B, L, T_in, C) -> (B, L, n_frames, C) using true frame times.
    Output frame j is at t_out0 + j / frame_rate_out seconds (t_out0 = 0 for torch.stft center=True)."""
    t_in = feats.shape[2]
    t_out = torch.arange(n_frames, device=feats.device, dtype=torch.float32) / frame_rate_out + t_out0
    pos = (t_out - t0) * frame_rate_in
    pos = pos.clamp(0, t_in - 1)
    i0 = pos.floor().long()
    i1 = (i0 + 1).clamp(max=t_in - 1)
    w = (pos - i0.float()).view(1, 1, -1, 1)
    return feats[:, :, i0] * (1 - w) + feats[:, :, i1] * w


# -------------------------------------------------------------------- loading / cache
def _find_checkpoint(path):
    if path is None:
        return None, None
    if os.path.isfile(path):
        ckpt = path
        root = os.path.dirname(path)
        while root and not os.path.isfile(os.path.join(root, 'args.json')) and os.path.dirname(root) != root:
            root = os.path.dirname(root)
    else:
        root = path
        found = sorted(glob.glob(os.path.join(path, '**', 'model.safetensors'), recursive=True))
        if not found:
            raise FileNotFoundError(f'No model.safetensors under {path}')
        ckpt = found[-1]
    args_path = os.path.join(root, 'args.json')
    return ckpt, (args_path if os.path.isfile(args_path) else None)


def _resolve_cfgs(checkpoint, model_overrides=None, preprocess_overrides=None):
    ckpt, args_path = _find_checkpoint(checkpoint)
    model_cfg = dict(embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4.0, patch_size=[4, 16], use_swiglu=True)
    preprocess_cfg = dict(sample_rate=24000, hop_size=240, n_fft=1024, win_size=1024, n_mels=128,
                          fmin=0, fmax=12000, normalize=True, flip_ft=True)
    if args_path:
        a = _load_loose_json(args_path)
        model_cfg.update({k: a['model'][k] for k in model_cfg if k in a['model']})
        preprocess_cfg.update(a['preprocess'])
    model_cfg.update(model_overrides or {})
    preprocess_cfg.update(preprocess_overrides or {})
    return ckpt, model_cfg, preprocess_cfg


def encoder_dims(checkpoint, model_overrides=None, preprocess_overrides=None, pool_channels=128):
    """(num_states, cond_channels) without loading any weights."""
    _, m, p = _resolve_cfgs(checkpoint, model_overrides, preprocess_overrides)
    return m['depth'] + 1, (p['n_mels'] // m['patch_size'][1]) * pool_channels


def build_feature_extractor(checkpoint: Optional[str], branch: str = 'student',
                            model_overrides: Optional[dict] = None,
                            preprocess_overrides: Optional[dict] = None) -> PupuM2DFeatureExtractor:
    ckpt, model_cfg, preprocess_cfg = _resolve_cfgs(checkpoint, model_overrides, preprocess_overrides)

    state = None
    qk_norm = False
    if ckpt:
        from safetensors.torch import load_file
        raw = load_file(ckpt)
        raw = {re.sub(r'^(module\.|_orig_mod\.)+', '', k): v for k, v in raw.items()}
        state = {}
        for k, v in raw.items():
            if k.startswith('patch_embed.'):
                state[k] = v
            elif k.startswith(branch + '.'):
                state['student.' + k[len(branch) + 1:]] = v
        qk_norm = any('.attn.q_norm.' in k for k in state)
        del raw
    else:
        warnings.warn('Stem Fission: no PupuM2D checkpoint given, using a RANDOMLY initialised encoder '
                      '(only useful for smoke tests).')

    enc = PupuM2DFeatureExtractor(model_cfg, preprocess_cfg, qk_norm=qk_norm)
    if state is not None:
        missing, unexpected = enc.load_state_dict(state, strict=False)
        missing = [k for k in missing if k not in ('mel_basis', 'window')]
        if missing or unexpected:
            raise RuntimeError(f'PupuM2D load mismatch. missing={missing[:5]}... unexpected={unexpected[:5]}...')
    enc.eval().requires_grad_(False)
    return enc


def get_feature_extractor(checkpoint, device, branch='student', model_overrides=None,
                          preprocess_overrides=None, dtype=torch.float32) -> PupuM2DFeatureExtractor:
    """Shared frozen encoder per (checkpoint, device). Built once on CPU, copied to each device."""
    key_base = (os.path.abspath(checkpoint) if checkpoint else None, branch,
                json.dumps(model_overrides or {}, sort_keys=True),
                json.dumps(preprocess_overrides or {}, sort_keys=True), str(dtype))
    key = key_base + (str(device),)
    with _CACHE_LOCK:
        if key not in _CACHE:
            cpu_key = key_base + ('cpu-master',)
            if cpu_key not in _CACHE:
                _CACHE[cpu_key] = build_feature_extractor(checkpoint, branch, model_overrides, preprocess_overrides)
            master = _CACHE[cpu_key]
            if torch.device(device).type == 'cpu':
                _CACHE[key] = master
            else:
                import copy
                enc = copy.deepcopy(master).to(device=device, dtype=dtype)
                # keep the mel front end in float32 even when the weights are stored in bf16
                enc.mel_basis = enc.mel_basis.float()
                enc.window = enc.window.float()
                _CACHE[key] = enc
        return _CACHE[key]
