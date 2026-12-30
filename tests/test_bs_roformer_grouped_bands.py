from unittest.mock import patch

import pytest
import torch
from torch import nn

from models.bs_roformer import BSRoformer
from models.bs_roformer.bs_roformer import BandSplit, MaskEstimator


# The same width occurs in separate runs, with a single wider band between them.
WIDTHS = (4, 4, 12, 4, 4, 8)


@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('mps', marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs MPS')),
])
@pytest.mark.parametrize('mask', [False, True])
@torch.inference_mode()
def test_grouping_preserves_band_order_and_reads_current_weights(device, mask):
    def make(grouped):
        if mask:
            layer = MaskEstimator(16, WIDTHS, depth=2, grouped_bands=grouped)
        else:
            layer = BandSplit(16, WIDTHS, grouped_bands=grouped)
        return layer.eval().to(device)

    torch.manual_seed(211)
    shape = (len(WIDTHS), 16) if mask else (sum(WIDTHS),)
    x = torch.randn(7, 2, *shape).transpose(0, 1).to(device)
    grouped = make(True)
    for _ in range(2):
        ordinary = make(False)
        grouped.load_state_dict(ordinary.state_dict(), strict=True)
        with patch.object(grouped, '_grouped_forward', wraps=grouped._grouped_forward) as run:
            actual = grouped(x)
            run.assert_called_once()
        torch.testing.assert_close(actual, ordinary(x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('stereo', [False, True])
@torch.inference_mode()
def test_grouped_model_with_reordered_heads(stereo):
    torch.manual_seed(22)
    options = dict(dim=16, depth=1, stereo=stereo, num_stems=3, heads=2, dim_head=8)
    normal = BSRoformer(**options).eval()
    grouped = BSRoformer(**options, grouped_bands=True).eval()
    grouped.load_state_dict(normal.state_dict(), strict=True)
    x = torch.randn(1, 2 if stereo else 1, 8193)
    torch.testing.assert_close(grouped(x, active_stem_ids=[2, 0]), normal(x)[:, [2, 0]],
                               rtol=1e-5, atol=1e-6)


def test_gradients_and_training_use_the_original_layers():
    layer = BandSplit(16, WIDTHS, grouped_bands=True)
    x = torch.randn(2, 7, sum(WIDTHS), requires_grad=True)
    with patch.object(layer, '_grouped_forward', side_effect=AssertionError):
        with torch.no_grad():
            layer(x)
        layer.eval()(x).sum().backward()
    assert x.grad is not None
    assert all(p.grad is not None for p in layer.parameters())


@torch.inference_mode()
def test_custom_layers_hooks_autocast_and_other_depths_use_original_path():
    class AdaptedLinear(nn.Linear):
        def forward(self, x):
            return super().forward(x) + 1

    x = torch.randn(2, 7, len(WIDTHS), 16)
    for depth in (1, 3):
        mask = MaskEstimator(16, WIDTHS, depth, grouped_bands=True).eval()
        with patch.object(mask, '_grouped_forward', side_effect=AssertionError):
            mask(x)
    mask = MaskEstimator(16, WIDTHS, 2, grouped_bands=True).eval()
    with patch.object(mask, '_grouped_forward', side_effect=AssertionError):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            mask(x)
        with mask.to_freqs[0][0][0].register_forward_hook(lambda *args: None):
            mask(x)
        mask.to_freqs[0][0][0] = nn.Linear(16, 64, bias=False)
        mask(x)
        mask.to_freqs[0][0][0] = AdaptedLinear(16, 64)
        mask(x)
