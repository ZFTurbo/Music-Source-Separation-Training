"""CPU tests for the Stem Fission model with a tiny, randomly initialised PupuM2D encoder.

No downloads: the encoder checkpoint layout is emulated with a tiny safetensors file.
"""
import copy
import json

import pytest
import torch
import yaml

pytest.importorskip("timm")
pytest.importorskip("safetensors")

from models.stem_fission_unofficial import StemFission  # noqa: E402
from models.stem_fission_unofficial import pupum2d_features as pf  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Stem Fission. no PupuM2D checkpoint")

TINY_ENCODER = dict(embed_dim=32, depth=2, num_heads=2)


def tiny_kwargs(**over):
    kw = dict(
        dim=32, depth=2, heads=2, dim_head=16,
        stft_n_fft=256, stft_hop_length=64, stft_win_length=256,
        sfc_dim=16, sfc_num_bands=8, sfc_heads=2, sfc_chunk_rows=16,
        pupum2d_checkpoint=None, pupum2d_model_overrides=TINY_ENCODER,
        cond_pool_channels=8, adapter_hidden=16,
        multi_stft_resolutions_window_sizes=(256, 128),
    )
    kw.update(over)
    return kw


@pytest.fixture
def audio():
    torch.manual_seed(0)
    return torch.randn(2, 2, 22050) * 0.1


def test_forward_shapes(audio):
    torch.manual_seed(0)
    model = StemFission(**tiny_kwargs()).eval()
    with torch.no_grad():
        out = model(audio)
    assert out.shape == audio.shape

    # zero_dc drops the DC bin of every stem, so switch it off to check exact mixture consistency
    model4 = StemFission(**tiny_kwargs(num_stems=4, zero_dc=False)).eval()
    with torch.no_grad():
        out4 = model4(audio)
    assert out4.shape == (2, 4, 2, audio.shape[-1])
    # mixture consistency: the stems sum back to the mixture (up to the STFT round trip)
    assert torch.allclose(out4.sum(1), audio, atol=1e-5)


def test_encoder_is_not_part_of_the_module(audio):
    torch.manual_seed(0)
    model = StemFission(**tiny_kwargs())
    with torch.no_grad():
        model.eval()(audio)  # builds and caches the encoder
    keys = list(model.state_dict())
    assert not any(k.startswith(("student.", "patch_embed.")) or ".student." in k for k in keys)
    names = [n for n, _ in model.named_parameters()]
    assert not any("student" in n for n in names)
    copy.deepcopy(model)  # what AveragedModel does for EMA


def test_zero_initialised_adapters_do_not_change_the_output(audio):
    torch.manual_seed(0)
    model = StemFission(**tiny_kwargs()).eval()
    with torch.no_grad():
        conditioned = model(audio)
        model.use_conditioning = False
        plain = model(audio)
    assert torch.equal(conditioned, plain)


def test_single_pass_checkpoint_loads_into_mimo_model_unchanged(audio):
    torch.manual_seed(0)
    single = StemFission(**tiny_kwargs()).eval()
    mimo = StemFission(**tiny_kwargs(num_passes=3)).eval()
    missing, unexpected = mimo.load_state_dict(single.state_dict(), strict=False)
    assert sorted(missing) == ['feedback_proj.0.bias', 'feedback_proj.0.weight', 'pass_emb']
    assert unexpected == []
    with torch.no_grad():
        assert torch.allclose(mimo(audio), single(audio), atol=1e-6)


def test_detach_passes(audio):
    # with a loss on the last pass only, the embedding of the first pass gets a gradient only through the estimates
    grads = []
    for detach in (True, False):
        torch.manual_seed(0)
        model = StemFission(**tiny_kwargs(num_passes=2, pass_loss_weights=[0, 1], detach_passes=detach)).train()
        torch.nn.init.normal_(model.feedback_proj[0].weight, std=0.1)
        model(audio, torch.zeros_like(audio)).backward()
        grads.append(model.pass_emb.grad.view(2, -1)[0].abs().sum().item())
    assert grads[0] == 0 and grads[1] > 0


@pytest.mark.parametrize("num_passes", [1, 3])
def test_training_step(audio, num_passes):
    torch.manual_seed(0)
    model = StemFission(**tiny_kwargs(num_passes=num_passes, use_torch_checkpoint=True)).train()
    target = torch.randn(2, 1, 2, audio.shape[-1]) * 0.05
    loss, (l1, mr) = model(audio, target, return_loss_breakdown=True)
    assert torch.isfinite(loss) and l1 > 0 and mr > 0
    loss.backward()
    assert model.adapters[0].gate.grad is not None and model.adapters[0].gate.grad.abs().sum() > 0
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_align_to_frames_uses_frame_centres():
    # a ramp on the 25 Hz grid must come out as the same ramp in seconds on the 100 Hz grid
    t_in = torch.arange(10, dtype=torch.float32)
    t0, rate_in, rate_out = 0.02, 25.0, 100.0
    feats = (t0 + t_in / rate_in).view(1, 1, -1, 1)
    out = pf.align_to_frames(feats, t0, rate_in, 30, rate_out).flatten()
    expected = (torch.arange(30) / rate_out).clamp(min=t0, max=t0 + 9 / rate_in)
    assert torch.allclose(out, expected, atol=1e-6)


def test_loading_a_pupum2d_checkpoint_folder(tmp_path):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    student = pf.PupuM2DFeatureExtractor(dict(TINY_ENCODER, mlp_ratio=4.0, patch_size=[4, 16]),
                                         dict(sample_rate=24000, hop_size=240, n_fft=1024, win_size=1024,
                                              n_mels=128, fmax=12000))
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.data.add_(1.0)
    state = {k: v for k, v in student.state_dict().items() if k.startswith("patch_embed.")}
    state.update({k: v for k, v in student.state_dict().items() if k.startswith("student.")})
    state.update({"teacher." + k[len("student."):]: v
                  for k, v in teacher.state_dict().items() if k.startswith("student.")})
    folder = tmp_path / "pupum2d_tiny"
    ckpt = folder / "checkpoint" / "step-1"
    ckpt.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(ckpt / "model.safetensors"))
    # the released args.json files contain trailing commas
    args = {"model": dict(TINY_ENCODER, patch_size=[4, 16], use_swiglu=True, qk_norm=True),
            "preprocess": {"sample_rate": 24000, "hop_size": 240, "n_fft": 1024, "win_size": 1024,
                           "n_mels": 128, "fmin": 0, "fmax": 12000, "normalize": True, "flip_ft": True}}
    (folder / "args.json").write_text(json.dumps(args, indent=2).replace("\n}", ",\n}"))

    assert pf.encoder_dims(str(folder), pool_channels=8) == (3, 64)
    loaded = pf.build_feature_extractor(str(folder))
    # no q_norm/k_norm tensors in the checkpoint -> qk_norm is off, whatever args.json says
    assert not any(".q_norm." in k for k in loaded.state_dict())
    w = "student.blocks.0.attn.qkv.weight"
    assert torch.equal(loaded.state_dict()[w], student.state_dict()[w])
    loaded_teacher = pf.build_feature_extractor(str(folder), branch="teacher")
    assert torch.equal(loaded_teacher.state_dict()[w], teacher.state_dict()[w])

    states, _ = loaded(torch.randn(1, 2, 44100) * 0.1, 44100, pool_channels=8, autocast_dtype=None)
    assert states.shape == (1, 3, 25, 64)


def test_get_model_from_config(tmp_path):
    from utils.settings import INTERNAL_LOSS_MODELS, get_model_from_config

    assert "stem_fission_unofficial" in INTERNAL_LOSS_MODELS
    config = {
        "audio": {"chunk_size": 22050, "num_channels": 2, "sample_rate": 44100, "min_mean_abs": 0.0},
        "model": tiny_kwargs(multi_stft_resolutions_window_sizes=[256, 128]),
        "training": {"batch_size": 1, "instruments": ["vocals", "other"], "target_instrument": "vocals",
                     "lr": 1e-4, "optimizer": "adam", "use_amp": False},
        "inference": {"batch_size": 1, "num_overlap": 2},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    model, cfg = get_model_from_config("stem_fission_unofficial", str(path))
    assert isinstance(model, StemFission)


@pytest.mark.parametrize("official", [False, True])
def test_features_do_not_depend_on_the_outer_autocast(official):
    # train.py and demix run the model under autocast: the resampler and the mel filters must stay in fp32
    torch.manual_seed(0)
    encoder = pf.build_feature_extractor(None, model_overrides=dict(embed_dim=32, depth=2, num_heads=2))
    audio = torch.randn(1, 2, 44100) * 0.1
    expected, _ = encoder(audio, 44100, 8, official=official)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features, _ = encoder(audio, 44100, 8, official=official)
    torch.testing.assert_close(features, expected, rtol=0, atol=0)
