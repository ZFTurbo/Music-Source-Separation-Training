# From https://github.com/orenegaillard/DR-RoFormer (MIT licence, Orène Gaillard). DESIGN.md, notes/ and tools/
# mentioned below refer to that repository.
# DR-RoFormer: mel band layout and the SFC band-prior bias.
# Original code (MIT). The layout reproduces the nonzero pattern of librosa.filters.mel
# (Slaney mel scale, htk=False) as used by MSST's Mel-Band RoFormer, with the DC bin forced into
# the first band and the Nyquist bin into the last (2310.01809; MSST mel_band_roformer.py).
# The bias initialisation follows Eq. 14 of Saijo et al., "Input-Adaptive Spectral Feature
# Compression" (2602.08671), with the in-band sign corrected as in notes/2602.08671.md.
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch


def _hz_to_mel(f: float) -> float:
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    return min_log_mel + math.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp


def _mel_to_hz(m: float) -> float:
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    return min_log_hz * math.exp(logstep * (m - min_log_mel)) if m >= min_log_mel else f_sp * m


def mel_band_ranges(n_bands: int, sample_rate: int = 44100, n_fft: int = 2048) -> List[Tuple[int, int]]:
    """Inclusive (start, end) STFT-bin range of each overlapping mel band; every bin is covered."""
    n_bins = n_fft // 2 + 1
    freqs = [i * sample_rate / n_fft for i in range(n_bins)]
    lo, hi = _hz_to_mel(0.0), _hz_to_mel(sample_rate / 2)
    edges = [_mel_to_hz(lo + (hi - lo) * i / (n_bands + 1)) for i in range(n_bands + 2)]
    ranges = []
    for i in range(n_bands):
        bins = [k for k, f in enumerate(freqs) if edges[i] < f < edges[i + 2]]
        if not bins:  # very narrow low band: take the nearest bin
            c = min(range(n_bins), key=lambda k: abs(freqs[k] - edges[i + 1]))
            bins = [c]
        ranges.append([min(bins), max(bins)])
    ranges[0][0] = 0
    ranges[-1][1] = n_bins - 1
    covered = set()
    for s, e in ranges:
        covered.update(range(s, e + 1))
    assert covered == set(range(n_bins)), "mel layout leaves bins uncovered"
    return [tuple(r) for r in ranges]


def ranges_from_sizes(freqs_per_bands: Sequence[int], n_bins: int) -> List[Tuple[int, int]]:
    """Contiguous inclusive bin ranges from band sizes (BS-RoFormer's freqs_per_bands); they must cover all bins."""
    sizes = [int(f) for f in freqs_per_bands]
    if sum(sizes) != n_bins or min(sizes) < 1:
        raise ValueError(f"freqs_per_bands must be positive and sum to {n_bins} STFT bins, got sum {sum(sizes)}")
    out, s = [], 0
    for f in sizes:
        out.append((s, s + f - 1))
        s += f
    return out


def band_prior_bias(ranges: List[Tuple[int, int]], n_bins: int) -> torch.Tensor:
    """P[k, f]: 0 .. -0.5 inside band k (by distance from its centre, normalised by width),
    minus the distance in bins to the nearest band edge outside it (2602.08671 Eq. 14)."""
    K = len(ranges)
    P = torch.empty(K, n_bins)
    f = torch.arange(n_bins, dtype=torch.float32)
    for k, (s, e) in enumerate(ranges):
        width = float(e - s + 1)
        centre = (s + e) / 2.0
        inside = (f >= s) & (f <= e)
        P[k] = torch.where(inside, -(f - centre).abs() / width,
                           torch.where(f > e, e - f, f - s))
    return P


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> torch.Tensor:
    """Triangular Slaney-scale mel filters with Slaney area normalisation, as librosa.filters.mel
    (htk=False, norm='slaney'). Shape [n_mels, n_fft // 2 + 1]."""
    n_bins = n_fft // 2 + 1
    freqs = torch.linspace(0, sample_rate / 2, n_bins, dtype=torch.float64)
    lo, hi = _hz_to_mel(0.0), _hz_to_mel(sample_rate / 2)
    pts = torch.tensor([_mel_to_hz(lo + (hi - lo) * i / (n_mels + 1)) for i in range(n_mels + 2)], dtype=torch.float64)
    fdiff = pts[1:] - pts[:-1]
    ramps = pts[:, None] - freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = torch.clamp(torch.minimum(lower, upper), min=0.0)
    w = w * (2.0 / (pts[2:] - pts[:-2]))[:, None]
    return w.float()
