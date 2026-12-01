from types import SimpleNamespace

import pytest
import torch

from models.bs_roformer import BSRoformer
import models.bs_roformer.attend as attend_mod
from models.bs_roformer.attend import Attend, FlashAttentionConfig


@pytest.mark.parametrize('major,minor', [(9, 4), (10, 3), (11, 0), (12, 0)])
@pytest.mark.parametrize('os_name', ['posix', 'nt'])
def test_rocm_enables_sdpa_fallbacks(monkeypatch, major, minor, os_name):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.version, 'hip', '6.2.0')
    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _device: SimpleNamespace(major=major, minor=minor),
    )
    monkeypatch.setattr(attend_mod.os, 'name', os_name)

    attn = Attend(flash=True)

    assert attn.cuda_config == FlashAttentionConfig(
        enable_flash=True,
        enable_math=True,
        enable_mem_efficient=True,
    )


@pytest.mark.parametrize(
    'os_name,major,minor,expected',
    [
        ('posix', 8, 0, FlashAttentionConfig(True, False, False)),
        ('posix', 8, 9, FlashAttentionConfig(True, False, False)),
        ('posix', 7, 5, FlashAttentionConfig(False, True, True)),
        ('nt', 8, 9, FlashAttentionConfig(False, True, True)),
        ('nt', 7, 5, FlashAttentionConfig(False, True, True)),
    ],
)
def test_nvidia_cuda_config_unchanged(monkeypatch, os_name, major, minor, expected):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.version, 'hip', None)
    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _device: SimpleNamespace(major=major, minor=minor),
    )
    monkeypatch.setattr(attend_mod.os, 'name', os_name)

    attn = Attend(flash=True)

    assert attn.cuda_config == expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason='ROCm GPU required',
)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_rocm_attend_training_matches_reference(dtype):
    torch.manual_seed(0)
    q = torch.randn(2, 4, 64, 32, device='cuda', dtype=dtype, requires_grad=True)
    k = torch.randn(2, 4, 64, 32, device='cuda', dtype=dtype, requires_grad=True)
    v = torch.randn(2, 4, 64, 32, device='cuda', dtype=dtype, requires_grad=True)

    flash_attn = Attend(dropout=0.0, flash=True).cuda().train()
    ref_attn = Attend(dropout=0.0, flash=False).cuda().train()

    out = flash_attn(q, k, v)
    out.sum().backward()

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    ref = ref_attn(q_ref, k_ref, v_ref)
    ref.sum().backward()

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(v.grad, v_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason='ROCm GPU required',
)
@pytest.mark.parametrize('use_amp', [False, True])
def test_rocm_bs_roformer_training_step(use_amp):
    torch.manual_seed(0)
    model = BSRoformer(
        dim=32,
        depth=1,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        dim_head=16,
        heads=2,
        flash_attn=True,
        freqs_per_bands=(11, 11, 11),
        stft_n_fft=64,
        stft_hop_length=16,
        stft_win_length=64,
    ).cuda().train()

    x = torch.randn(1, 2, 512, device='cuda')
    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
        out = model(x)
    out.float().sum().backward()

    assert out.shape == (1, 1, 2, 512)
    assert torch.isfinite(out).all()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
