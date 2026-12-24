"""CPU tests for DR-RoFormer (tiny models, no downloads)."""
import pytest
import torch
from ml_collections import ConfigDict

from models.dr_roformer import DRRoFormer

TINY = dict(fine_dim=32, fine_heads=2, body_dim=64, body_depth=2, body_heads=2, dim_head=16,
            sfc_dim=16, sfc_heads=2, sfc_chunk_frames=16, use_torch_checkpoint=False)


def tiny(**over):
    torch.manual_seed(0)
    return DRRoFormer(**{**TINY, **over})


@pytest.mark.parametrize("length", [44100, 44100 + 1234, 3 * 44100 + 7])
def test_forward_shape_any_length(length):
    model = tiny().eval()
    x = torch.randn(2, 2, length) * 0.1
    with torch.no_grad():
        y = model(x)
    assert y.shape[0] == 2 and y.shape[-2:] == (2, length)
    assert torch.isfinite(y).all()


def test_internal_loss_backward():
    # train.py calls model(x, y, active_stem_ids=...) for INTERNAL_LOSS_MODELS; y is [B, 1, C, L] or [B, C, L]
    model = tiny().train()
    x = torch.randn(2, 2, 44100) * 0.1
    for y in (torch.randn(2, 1, 2, 44100) * 0.05, torch.randn(2, 2, 44100) * 0.05):
        model.zero_grad()
        loss = model(x, y, active_stem_ids=None)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_get_model_from_config_and_shipped_configs():
    from utils.settings import INTERNAL_LOSS_MODELS, get_model_from_config

    assert "dr_roformer" in INTERNAL_LOSS_MODELS
    for path, params_m in (("configs/config_vocals_dr_roformer.yaml", 88.39),
                           ("configs/config_vocals_dr_roformer_s.yaml", 14.86)):
        model, config = get_model_from_config("dr_roformer", path)
        assert isinstance(model, DRRoFormer)
        assert config.training.target_instrument == "vocals"
        n = sum(p.numel() for p in model.parameters()) / 1e6
        assert abs(n - params_m) < 0.01, (path, n)


def test_demix_overlap_add():
    from utils.model_utils import demix

    model = tiny().eval()
    config = ConfigDict({
        "audio": {"chunk_size": 44100, "num_channels": 2, "sample_rate": 44100},
        "inference": {"batch_size": 2, "num_overlap": 2},
        "training": {"instruments": ["vocals", "other"], "target_instrument": "vocals", "use_amp": False},
    })
    mix = torch.randn(2, 3 * 44100 + 500) * 0.1
    out = demix(config, model, mix, "cpu", "dr_roformer")
    assert set(out) == {"vocals"} and out["vocals"].shape == tuple(mix.shape)


def test_half_flag_is_ignored():
    from utils.model_utils import half_model

    model = tiny()
    assert half_model(model, ConfigDict({"training": {"use_amp": True}})) is model
    assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cpu_autocast_forward_backward(dtype):
    model = tiny().train()
    x = torch.randn(1, 2, 44100) * 0.1
    y = torch.randn(1, 1, 2, 44100) * 0.05
    with torch.autocast("cpu", dtype=dtype):
        loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()
