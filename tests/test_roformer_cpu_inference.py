import pytest
import torch
from rotary_embedding_torch import RotaryEmbedding

from models.bs_roformer import BSConformer, BSRoformer, MelBandConformer, MelBandRoformer
from models.bs_roformer import attend, bs_conformer, bs_roformer, mel_band_conformer, mel_band_roformer
from models.bs_roformer.attend import rotate_queries_and_keys, run_in_slices


def _library(rotary_embed, q, k):
    return rotary_embed.rotate_queries_or_keys(q), rotary_embed.rotate_queries_or_keys(k)


@pytest.mark.parametrize('length', [1, 62, 1723])
def test_rotation_matches_the_library(length):
    torch.manual_seed(0)
    # same layout as in the attention: queries, keys and values are next to each other
    q, k, _ = torch.randn(2, length, 3, 4, 64).permute(2, 0, 3, 1, 4)
    expected = _library(RotaryEmbedding(dim=64), q, k)
    before = q.clone()
    with torch.no_grad():
        result = rotate_queries_and_keys(RotaryEmbedding(dim=64), q, k)
    for a, b in zip(result, expected):
        assert a.shape == b.shape and a.dtype == b.dtype
        torch.testing.assert_close(a, b, rtol=0, atol=2e-6)
    assert torch.equal(q, before)


@pytest.mark.parametrize('dtype, dim, grad', [
    (torch.float32, 64, True),  # training
    (torch.float64, 64, False),
    (torch.float32, 80, False),  # only a part of the features is rotated
])
def test_rotation_leaves_other_cases_to_the_library(dtype, dim, grad):
    q, k = torch.randn(2, 1, 2, 10, dim, dtype=dtype)
    q.requires_grad_(grad)
    with torch.set_grad_enabled(grad):
        result = rotate_queries_and_keys(RotaryEmbedding(dim=64), q, k)
        for a, b in zip(result, _library(RotaryEmbedding(dim=64), q, k)):
            assert torch.equal(a, b)
    if grad:
        result[0].sum().backward()
        assert q.grad is not None


def test_slices():
    x = torch.randn(10, 7, 3)
    shapes = []

    def fn(t):
        shapes.append(len(t))
        return t.cumsum(dim=1)

    for max_positions, expected in ((28, [4, 4, 2]), (70, [10]), (1000, [10]), (3, [1] * 10)):
        shapes.clear()
        with torch.no_grad():
            assert torch.equal(run_in_slices(fn, x, max_positions), x.cumsum(dim=1))
        assert shapes == expected

    shapes.clear()
    assert torch.equal(run_in_slices(fn, x, 7), x.cumsum(dim=1))  # with gradients, for training
    assert shapes == [10]


def test_slices_depend_on_the_device(monkeypatch):
    shapes = []

    def fn(t):
        shapes.append(len(t))
        return t

    monkeypatch.setitem(attend.SLICE_POSITIONS, 'cpu', 28)
    with torch.no_grad():
        run_in_slices(fn, torch.zeros(10, 7, 3))
        run_in_slices(fn, torch.zeros(10, 7, 3, device='meta'))  # any other device
    assert shapes == [4, 4, 2, 10]


@pytest.mark.parametrize('model_class, module, options', [
    (BSRoformer, bs_roformer, {}),
    (BSRoformer, bs_roformer, {'linear_transformer_depth': 1}),
    (MelBandRoformer, mel_band_roformer, {'num_bands': 8}),
    (BSConformer, bs_conformer, {}),
    (MelBandConformer, mel_band_conformer, {'num_bands': 8}),
])
def test_models_give_the_same_sound(monkeypatch, model_class, module, options):
    torch.manual_seed(0)
    model = model_class(dim=16, depth=2, stereo=True, num_stems=2, dim_head=8, heads=2, **options).eval()
    audio = torch.randn(1, 2, 16384)
    slices = []

    def small_slices(fn, x):
        def count(t):
            slices.append(len(t))
            return fn(t)
        return run_in_slices(count, x, max_positions=100)

    if hasattr(module, 'run_in_slices'):
        monkeypatch.setattr(module, 'run_in_slices', small_slices)
    with torch.no_grad():
        result = model(audio)
    assert model_class not in (BSRoformer, MelBandRoformer) or len(slices) > 2 * len(model.layers)

    if hasattr(module, 'run_in_slices'):
        monkeypatch.setattr(module, 'run_in_slices', lambda fn, x: fn(x))
    monkeypatch.setattr(module, 'rotate_queries_and_keys', _library)
    with torch.no_grad():
        expected = model(audio)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-5)
    assert expected.abs().max() > 1e-2


@pytest.mark.skipif(not torch.xpu.is_available(), reason='needs an Intel GPU')
def test_same_sound_on_an_intel_gpu(monkeypatch):
    monkeypatch.setitem(attend.SLICE_POSITIONS, 'xpu', 100)
    torch.manual_seed(0)
    model = BSRoformer(dim=16, depth=2, stereo=True, num_stems=2, dim_head=8, heads=2).eval()
    audio = torch.randn(1, 2, 16384)
    with torch.no_grad():
        expected = model(audio)
        result = model.to('xpu')(audio.to('xpu')).cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-4)
