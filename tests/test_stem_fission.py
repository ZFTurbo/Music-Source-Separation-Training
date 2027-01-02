"""CPU tests for the official Stem Fission networks with tiny random weights (no downloads)."""
import copy
from unittest.mock import patch

import pytest
import torch
import yaml

from models.stem_fission import StemFission
from models.stem_fission import stem_fission as sf
from models.stem_fission.encoder import AudioEncoder, EncoderConfig
from models.stem_fission.rotary import apply_rotary, rotary_embedding

pytestmark = pytest.mark.filterwarnings("ignore:Stem Fission. no encoder_checkpoint")

FOUR = ['vocals', 'drums', 'bass', 'other']
LARGE = dict(separators=[{'stems': ['vocals']}, {'stems': ['drums']}, {'stems': ['bass']}], residual='other',
             refinement_passes=3, strides=[1, 1])
SMALL = dict(separators=[{'stems': ['drums', 'bass', 'other', 'vocals']}], strides=[1, 2, 4, 2, 1],
             conv_kernel=3, value_gain=True)
DEREVERB = dict(separators=[{'stems': ['vocals']}], residual='reverb', strides=[1, 1], value_gain=True,
                band_bias=True, encoder_loudest_channel=True)


@pytest.fixture(autouse=True)
def clear_encoders():
    sf._ENCODERS.clear()
    yield
    sf._ENCODERS.clear()


def kwargs(variant, **over):
    kw = dict(stems=FOUR, encoder_dim=128, encoder_depth=1, encoder_heads=2, dim=16, heads=2, bands=6,
              spectral_dim=8, spectral_heads=2, multi_stft_resolutions_window_sizes=[512, 256])
    kw.update(variant)
    kw.update(over)
    return kw


def build(variant, **over):
    torch.manual_seed(0)
    model = StemFission(**kwargs(variant, **over))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.1)
    return model


@pytest.fixture
def audio():
    torch.manual_seed(1)
    return torch.randn(2, 2, 22050) * 0.1


def test_rotary_matches_the_complex_rotation():
    x, angles = torch.randn(3, 5, 8), torch.randn(5, 4)
    pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)
    torch.testing.assert_close(apply_rotary(x, rotary_embedding(angles)), expected)
    # torch.compile takes another branch, written with real numbers
    with patch.object(torch.compiler, 'is_compiling', return_value=True):
        torch.testing.assert_close(apply_rotary(x, rotary_embedding(angles)), expected)


@pytest.mark.parametrize('variant', [LARGE, SMALL])
def test_stems_follow_the_config_order(audio, variant):
    with torch.no_grad():
        reference = dict(zip(FOUR, build(variant).eval()(audio).unbind(1)))
        order = ['other', 'vocals', 'bass', 'drums']
        output = build(variant, stems=order).eval()(audio)
    assert output.shape == (2, 4, 2, audio.shape[-1])
    for name, stem in zip(order, output.unbind(1)):
        torch.testing.assert_close(stem, reference[name])


def test_residual_stem_completes_the_mixture(audio):
    with torch.no_grad():
        output = build(LARGE).eval()(audio)
    torch.testing.assert_close(output.sum(1), audio, atol=1e-5, rtol=0)


def test_only_needed_separators_are_built(audio):
    full, single = build(LARGE).eval(), build(LARGE, stems=['drums']).eval()
    assert list(full.separators) == ['vocals', 'drums', 'bass']
    assert list(single.separators) == ['drums']
    single.separators['drums'].load_state_dict(full.separators['drums'].state_dict())
    with torch.no_grad():
        output = single(audio)
        assert output.shape == audio.shape
        torch.testing.assert_close(output, full(audio)[:, 1])


def test_unknown_stem_is_rejected():
    with pytest.raises(ValueError, match='piano'):
        StemFission(**kwargs(LARGE, stems=['vocals', 'piano']))


def test_released_files_are_loaded(tmp_path, audio):
    torch.manual_seed(0)
    source = build(LARGE)
    encoder = AudioEncoder(EncoderConfig(dim=128, depth=1, heads=2))
    torch.save(encoder.state_dict(), tmp_path / 'encoder.pt')
    separators = []
    for name, network in source.separators.items():
        torch.save(network.state_dict(), tmp_path / f'{name}.pt')
        separators.append({'stems': [name], 'checkpoint': str(tmp_path / f'{name}.pt')})
    model = StemFission(**kwargs(LARGE, separators=separators, encoder_checkpoint=str(tmp_path / 'encoder.pt')))
    for name, tensor in source.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[name])
    with torch.no_grad():
        model.eval()(audio)
    loaded, = sf._ENCODERS.values()
    assert torch.equal(loaded.norm.weight, encoder.norm.weight)
    assert not any(parameter.requires_grad for parameter in loaded.parameters())


def test_missing_weights_say_where_to_get_them():
    separators = [{'stems': ['vocals'], 'checkpoint': 'pretrained/missing.pt'}]
    with pytest.raises(FileNotFoundError, match='huggingface.co/facebook/stem-fission'):
        StemFission(**kwargs(LARGE, stems=['vocals'], separators=separators))


def test_encoder_is_not_part_of_the_checkpoint(audio):
    model = build(LARGE, stems=['vocals']).eval()
    with torch.no_grad():
        expected = model(audio)
    assert all(name.startswith('separators.vocals.') for name in model.state_dict())
    ema = copy.deepcopy(model)  # what AveragedModel does for EMA
    with torch.no_grad():
        torch.testing.assert_close(ema(audio), expected)
    assert len(sf._ENCODERS) == 1


@pytest.mark.parametrize('variant, stems', [
    (LARGE, ['vocals']), (LARGE, FOUR), (SMALL, FOUR), (DEREVERB, ['vocals'])])
def test_checkpointing_does_not_change_loss_and_gradients(audio, variant, stems):
    target = torch.randn(2, len(stems), 2, audio.shape[-1]) * 0.05
    results = []
    for memory in (dict(), dict(use_torch_checkpoint=True, checkpoint_chunks=7)):
        model = build(variant, stems=stems, **memory).train()
        loss, (l1, stft) = model(audio, target, return_loss_breakdown=True)
        assert torch.isfinite(loss) and l1 > 0 and stft > 0
        loss.backward()
        results.append((loss.detach(), {name: p.grad for name, p in model.named_parameters()}))
    (loss, grads), (loss_saving, grads_saving) = results
    torch.testing.assert_close(loss_saving, loss)
    for name, grad in grads.items():
        assert grad is not None, name
        torch.testing.assert_close(grads_saving[name], grad, atol=1e-5, rtol=1e-3)


def test_loss_weights_every_pass(audio):
    target = torch.randn(2, 1, 2, audio.shape[-1]) * 0.05
    model = build(LARGE, stems=['vocals'], pass_loss_weights=[1, 2, 5]).train()
    with torch.no_grad():
        loss = model(audio, target[:, 0])
        parts = [sum(model._loss(estimate, target)) for estimate in model._separate(audio, 3)]
    torch.testing.assert_close(loss, (parts[0] + 2 * parts[1] + 5 * parts[2]) / 8)


def test_active_stem_ids(audio):
    model = build(SMALL).train()
    target = torch.randn(2, 4, 2, audio.shape[-1]) * 0.05
    with torch.no_grad():
        expected = sum(model._loss(model._separate(audio, 1)[0][:, [0, 2]], target[:, [0, 2]]))
        torch.testing.assert_close(model(audio, target, active_stem_ids=[0, 2]), expected)
        torch.testing.assert_close(model(audio, target[:, [0, 2]], active_stem_ids=[0, 2]), expected)


@pytest.mark.parametrize('name, stems, parameters', [
    ('musdb18_stem_fission_v1_large', FOUR, 194.4),
    ('vocals_stem_fission_v1_large', ['vocals'], 64.8),
    ('musdb18_stem_fission_v1_small', FOUR, 40.4),
    ('dereverb_stem_fission_v1_large', ['vocals'], 69.0),
])
def test_shipped_configs(tmp_path, name, stems, parameters):
    from utils.model_utils import prefer_target_instrument
    from utils.settings import INTERNAL_LOSS_MODELS, get_model_from_config

    assert 'stem_fission' in INTERNAL_LOSS_MODELS
    with open(f'configs/config_{name}.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    for separator in config['model']['separators']:
        assert separator['checkpoint'].startswith('pretrained/stem_fission/')
        separator['checkpoint'] = None
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    model, config = get_model_from_config('stem_fission', str(path))
    assert isinstance(model, StemFission)
    assert model.stems == stems == list(prefer_target_instrument(config))
    assert config.inference.get('chunk_size', config.audio.chunk_size) == 8 * 44100
    assert sum(p.numel() for p in model.parameters()) / 1e6 == pytest.approx(parameters, abs=0.1)


def test_dereverb_options_reach_the_networks(audio):
    model = build(DEREVERB, stems=['vocals', 'reverb']).eval()
    network = model.separators['vocals']
    assert model.encoder_config.loudest_channel
    assert all(layer.band.attention.bias.shape == (2, 6, 6) and layer.time.attention.bias is None
               for layer in network.layers)
    audio = torch.stack([audio[:, 0], 0.1 * audio[:, 1]], dim=1)
    left = audio[:, :1].expand(-1, 2, -1)
    with torch.no_grad():
        # the quieter channel must not change what the encoder sees
        torch.testing.assert_close(model._features(audio), model._features(left))
        output = model(audio)
        torch.testing.assert_close(output.sum(1), audio, atol=1e-5, rtol=0)
        attention, x = network.layers[0].band.attention, torch.randn(3, 6, 16)
        rotary = rotary_embedding(torch.zeros(6, 32))
        attention.bias.normal_(std=10)
        biased = attention(x, rotary)
        attention.bias.zero_()
        assert not torch.allclose(attention(x, rotary), biased, rtol=1e-2)


def test_half_inference_runs_without_autocast(audio):
    from ml_collections import ConfigDict
    from utils.model_utils import half_model

    model, config = build(LARGE).eval(), ConfigDict({'training': {'use_amp': True}})
    with torch.no_grad():
        expected = model(audio)
        assert half_model(model, config) is model
        output = model(audio)
    assert config.training.use_amp is False
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, expected, atol=0.02, rtol=0)


def test_compile_model_compiles_the_attention_blocks(audio):
    from utils.model_utils import compile_model

    model = build(LARGE, stems=['vocals']).eval()
    keys = list(model.state_dict())
    with torch.no_grad():
        expected = model(audio)
        with patch.object(torch, 'compile', side_effect=lambda function, **kw: function) as compiled:
            assert compile_model(model) is model
        assert compiled.call_count == 6  # time and band blocks of 2 layers, bins -> bands and bands -> bins
        assert all(layer.time._compiled_call_impl and layer.band._compiled_call_impl
                   for layer in model.separators['vocals'].layers)
        for module in model.modules():
            module._compiled_call_impl = None  # the tests don't need a C++ compiler
        torch.testing.assert_close(model(audio), expected)
    assert list(model.state_dict()) == keys
