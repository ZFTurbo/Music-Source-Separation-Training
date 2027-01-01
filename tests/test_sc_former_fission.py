"""CPU tests for SC-Former Fission with a tiny SC-Former and a tiny random PupuM2D encoder (no downloads)."""
import copy

import pytest
import torch
import yaml

pytest.importorskip("timm")
pytest.importorskip("safetensors")

from models.sc_former import SCFormer  # noqa: E402
from models.sc_former_fission import SCFormerFission  # noqa: E402
from models.stem_fission_unofficial import pupum2d_features as pf  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Stem Fission. no PupuM2D checkpoint")

TINY_ENCODER = dict(embed_dim=32, depth=2, num_heads=2)


def sc_kwargs(**over):
    kw = dict(
        sources=['vocals'], dims=[4, 8, 16], nfft=256, hop_size=64, conv_depths=[1, 1, 1, 1],
        num_dplayer=2, heads=2, dim_head=8, multi_stft_resolutions_window_sizes=(256, 128),
        multi_stft_n_fft=256,
    )
    kw.update(over)
    return kw


def fission_kwargs(**over):
    kw = sc_kwargs(pupum2d_checkpoint=None, pupum2d_model_overrides=TINY_ENCODER,
                   cond_pool_channels=8, adapter_hidden=16)
    kw.update(over)
    return kw


@pytest.fixture
def audio():
    torch.manual_seed(0)
    return torch.randn(2, 2, 22050) * 0.1


def test_forward_shapes(audio):
    torch.manual_seed(0)
    with torch.no_grad():
        assert SCFormerFission(**fission_kwargs()).eval()(audio).shape == (2, 1, 2, audio.shape[-1])
        two = SCFormerFission(**fission_kwargs(sources=['vocals', 'other'], num_passes=2)).eval()
        assert two(audio).shape == (2, 2, 2, audio.shape[-1])


def test_sc_former_checkpoint_loads_and_reproduces_sc_former(audio):
    torch.manual_seed(0)
    base = SCFormer(**sc_kwargs()).eval()
    model = SCFormerFission(**fission_kwargs()).eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert missing and all(k.startswith("adapters.") for k in missing)
    target = torch.randn(2, 1, 2, audio.shape[-1]) * 0.05
    with torch.no_grad():
        assert torch.allclose(model(audio), base(audio), atol=1e-6)
        assert torch.allclose(model(audio, target), base(audio, target), atol=1e-6)


def test_encoder_is_not_part_of_the_module(audio):
    torch.manual_seed(0)
    model = SCFormerFission(**fission_kwargs())
    with torch.no_grad():
        model.eval()(audio)
    assert not any("student" in k or k.startswith("patch_embed.") for k in model.state_dict())
    copy.deepcopy(model)  # what AveragedModel does for EMA


def test_adapter_before_odd_layer_equals_adding_it_before_the_rfft():
    # SC-Former runs odd dual-path layers on the RFFT over time; the adapter output is transformed
    # the same way, which is the same as adding it on frames before the feature conversion
    torch.manual_seed(0)
    model = SCFormerFission(**fission_kwargs())
    conv = model.separation_net.feature_conversion[0]
    x = torch.randn(2, 16, 5, 12)
    add = torch.randn(2, 12, 16)
    lhs = conv(x + model._as_feature(add, False, x.dtype))
    rhs = conv(x) + model._as_feature(add, True, x.dtype)
    assert torch.allclose(lhs, rhs, atol=1e-5)


def test_single_pass_checkpoint_loads_into_mimo_model_unchanged(audio):
    torch.manual_seed(0)
    single = SCFormerFission(**fission_kwargs()).eval()
    mimo = SCFormerFission(**fission_kwargs(num_passes=3)).eval()
    missing, unexpected = mimo.load_state_dict(single.state_dict(), strict=False)
    assert {k.split('.')[0] for k in missing} == {'feedback_conv', 'mimo_masks', 'pass_emb'}
    assert unexpected == []
    with torch.no_grad():
        assert torch.allclose(mimo(audio), single(audio), atol=1e-6)


def randomize(model):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith(('feedback_conv', 'mimo_masks', 'pass_emb')):
                parameter.normal_(std=0.05)
    return model


def test_mimo_estimates_add_up_to_the_mixture(audio):
    torch.manual_seed(0)
    model = randomize(SCFormerFission(**fission_kwargs(sources=['vocals', 'other'], num_passes=2))).eval()
    assert not model.residual_source  # two sources cover the mixture
    with torch.no_grad():
        frames = 348
        mixture = model.istft(model.stft(audio, frames).unsqueeze(1), audio.shape[-1])[:, 0]
        separated = model(audio)
        torch.testing.assert_close(separated.sum(1), mixture, atol=1e-5, rtol=0)
        # active_stem_ids only selects the output, a pass still uses all the sources
        torch.testing.assert_close(model(audio, active_stem_ids=[1]), separated[:, 1:], atol=1e-6, rtol=0)


def test_mimo_masks_are_applied_to_the_estimates(audio):
    # the same step written directly: K x K masks, then the mixture consistency projection
    torch.manual_seed(0)
    model = SCFormerFission(**fission_kwargs(num_passes=2))  # vocals and the rest of the mixture
    assert model.num_estimates == 2 and model.mask_rows == 2
    shape = (2, 2, 9, 5)
    est = torch.randn(2, *shape, dtype=torch.complex64).transpose(0, 1)
    mixture = est.sum(1)
    mask, difference = torch.randn(2, 4, 9, 5), torch.randn(2, 16, 9, 5)
    m = model._complex_masks(mask)
    d = model._complex_masks(difference, 2, 2)
    vocals = (m + d[:, 0, 0]) * est[:, 0] + (m + d[:, 0, 1]) * est[:, 1]
    rest = (1 - m + d[:, 1, 0]) * est[:, 0] + (1 - m + d[:, 1, 1]) * est[:, 1]
    expected = torch.stack([vocals, rest], 1) + ((mixture - vocals - rest) / 2).unsqueeze(1)
    torch.testing.assert_close(model._mix_estimates(mixture, est, [(mask, difference)]), expected)


def test_detach_passes(audio):
    # with a loss on the last pass only, the embedding of the first pass gets a gradient only through the estimates
    target = torch.randn(2, 1, 2, audio.shape[-1]) * 0.05
    losses, first_pass_grads = [], []
    for detach in (True, False):
        torch.manual_seed(0)
        model = randomize(SCFormerFission(**fission_kwargs(num_passes=2, pass_loss_weights=[0, 1],
                                                           detach_passes=detach))).train()
        loss = model(audio, target)
        loss.backward()
        losses.append(loss.item())
        first_pass_grads.append(model.pass_emb.grad.view(2, -1)[0].abs().sum().item())
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    assert first_pass_grads[0] == 0 and first_pass_grads[1] > 0
    assert SCFormerFission(**fission_kwargs()).detach_passes


def test_mimo_needs_two_sources():
    with pytest.raises(ValueError, match="residual_source"):
        SCFormerFission(**fission_kwargs(num_passes=2, residual_source=False))


@pytest.mark.parametrize("num_passes", [1, 3])
def test_training_step(audio, num_passes):
    torch.manual_seed(0)
    model = SCFormerFission(**fission_kwargs(num_passes=num_passes, use_torch_checkpoint=True)).train()
    target = torch.randn(2, 1, 2, audio.shape[-1]) * 0.05
    loss, (l1, mr) = model(audio, target, return_loss_breakdown=True)
    assert torch.isfinite(loss) and l1 > 0 and mr > 0
    loss.backward()
    for adapter in model.adapters:
        assert adapter.gate.grad is not None and adapter.gate.grad.abs().sum() > 0
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_conditioning_is_aligned_to_sc_former_frame_centres():
    # SC-Former pads nfft - hop on the left and uses center=False: frame j is centred at
    # ((j + 1) * hop - nfft / 2) / sr seconds
    model = SCFormerFission(**fission_kwargs(nfft=4096, hop_size=1024))
    sr, hop = 44100, 1024
    assert model._frame_time_offset() == pytest.approx((1024 - 2048) / sr)
    t0, rate_in = 0.02, 25.0
    feats = (t0 + torch.arange(40, dtype=torch.float32) / rate_in).view(1, 1, -1, 1)
    out = pf.align_to_frames(feats, t0, rate_in, 60, sr / hop, t_out0=model._frame_time_offset()).flatten()
    expected = ((torch.arange(60) + 1) * hop - 2048) / sr
    assert torch.allclose(out, expected.clamp(min=t0, max=t0 + 39 / rate_in), atol=1e-6)


def test_features_match_the_released_encoder():
    from models.stem_fission.encoder import AudioEncoder, EncoderConfig

    torch.manual_seed(0)
    model = SCFormerFission(**fission_kwargs(
        cond_pool_channels=128, hop_size=441, nfft=882,  # nfft = 2 hops: frame 0 at 0 s
        pupum2d_model_overrides=dict(embed_dim=128, depth=2, num_heads=2)))
    audio = torch.randn(1, 2, 44100) * 0.1
    n_frames = 100  # the released code works at 100 frames per second
    with torch.no_grad():
        ours = model._conditioning(audio, n_frames)
        encoder = pf.get_feature_extractor(None, torch.device("cpu"), "student", model.pupum2d_model_overrides, {},
                                           dtype=torch.float32)
        names = {"patch_embed.proj": "patch_embedding", "patch_embed.norm_layer": "patch_norm", "student.": "",
                 "norm1": "attention_norm", "attn.proj": "attention_out", "attn.qkv": "qkv",
                 "norm2": "feed_forward_norm", "mlp.fc1": "feed_forward_in", "mlp.fc2": "feed_forward_out"}
        weights = {}
        for key, value in encoder.state_dict().items():
            for old, new in names.items():
                key = key.replace(old, new)
            weights[key] = value
        released = AudioEncoder(EncoderConfig(dim=128, depth=2, heads=2)).eval()
        released.load_state_dict(weights)
        expected = released(audio).transpose(1, 2)
    assert ours.shape == expected.shape == (1, 3, n_frames, 1024)
    torch.testing.assert_close(ours, expected, atol=1e-3, rtol=0)


def test_get_model_from_config(tmp_path):
    from utils.settings import INTERNAL_LOSS_MODELS, get_model_from_config

    assert "sc_former_fission" in INTERNAL_LOSS_MODELS
    config = {
        "audio": {"chunk_size": 22050, "num_channels": 2, "sample_rate": 44100, "min_mean_abs": 0.0},
        "model": fission_kwargs(multi_stft_resolutions_window_sizes=[256, 128]),
        "training": {"batch_size": 1, "instruments": ["vocals", "other"], "target_instrument": "vocals",
                     "lr": 1e-4, "optimizer": "adam", "use_amp": False},
        "inference": {"batch_size": 1, "num_overlap": 2},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    model, _ = get_model_from_config("sc_former_fission", str(path))
    assert isinstance(model, SCFormerFission)


def test_shipped_config_matches_sc_former_layout():
    # the shipped config must build the same SC-Former, so sc_former checkpoints load into it
    with open("configs/config_vocals_sc_former_fission.yaml") as f:
        cfg = yaml.safe_load(f)["model"]
    with open("configs/config_musdb18_sc_former.yaml") as f:
        base_cfg = yaml.load(f, Loader=yaml.UnsafeLoader)["model"]
    shared = set(base_cfg) - {"sources", "use_torch_checkpoint"}
    assert {k: cfg[k] for k in shared} == {k: base_cfg[k] if not isinstance(base_cfg[k], tuple)
                                           else list(base_cfg[k]) for k in shared}
