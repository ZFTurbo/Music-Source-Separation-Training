"""CPU tests for the DeFormer integration (models/deformer is CC-BY-NC 4.0 third-party code)."""
import argparse

import numpy as np
import pytest
import torch
import yaml
from ml_collections import ConfigDict

from models.deformer import DeFormer, DeFormerConfig
from models.deformer.lowmem import DeFormerLowMem, build_deformer
from utils import model_utils

SOURCES = ['drums', 'bass', 'vocals', 'other']
TINY = dict(sources=SOURCES, segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


def tiny(**over):
    torch.manual_seed(0)
    return DeFormer(DeFormerConfig(**dict(TINY, **over))).eval()


def release_checkpoint(model, dtype=torch.float32):
    """The format of https://huggingface.co/facebook/DeFormer (upstream export_checkpoint)."""
    config = {k: v for k, v in vars(model.cfg).items() if k not in ('n_checkpointed', 'checkpoint_fusion')}
    return {'format_version': 1, 'config': config,
            'model': {k: v.to(dtype) for k, v in model.state_dict().items()}}


def test_forward_shape_and_fixed_window():
    model = tiny()
    with torch.no_grad():
        assert model(torch.randn(2, 2, 44100) * 0.1).shape == (2, 4, 2, 44100)
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 2, 1000))


@pytest.mark.parametrize('name,expected', [('s', 46.0e6), ('m', 152.5e6), ('paper', 155.8e6)])
def test_shipped_configs_match_released_models(name, expected):
    from utils.settings import get_model_from_config

    model, config = get_model_from_config('deformer', f'configs/config_deformer_{name}.yaml')
    assert abs(sum(p.numel() for p in model.parameters()) - expected) < 0.05e6
    assert config.audio.chunk_size == config.model.segment_samples
    assert list(config.training.instruments) == list(config.model.sources)


@pytest.mark.parametrize('type_', ['inference', 'train'])
def test_release_checkpoint_loads(tmp_path, type_):
    src = tiny()
    path = tmp_path / 'deformer_tiny.pt'
    torch.save(release_checkpoint(src, torch.bfloat16 if type_ == 'train' else torch.float32), path)
    dst = tiny()
    with torch.no_grad():
        for p in dst.parameters():
            p.zero_()
    args = argparse.Namespace(start_check_point=str(path), model_type='deformer', lora_checkpoint_loralib=None,
                              load_only_compatible_weights=False)
    checkpoint = torch.load(path, weights_only=False, map_location='cpu')
    model_utils.load_start_checkpoint(args, dst, checkpoint, type_=type_)
    for (name, a), b in zip(src.state_dict().items(), dst.state_dict().values()):
        assert torch.equal(a.to(torch.bfloat16 if type_ == 'train' else a.dtype).to(b.dtype), b), name


def test_fewer_sources_load_partially():
    # fine-tuning the 12-slot release on a 4-stem dataset: the shared weights load, slot tables are cropped
    src = tiny(sources=SOURCES * 3)
    dst = tiny()
    model_utils.load_not_compatible_weights(dst, release_checkpoint(src))
    s, d = src.state_dict(), dst.state_dict()
    assert torch.equal(s['encoder.0.band_convs.0.weight'], d['encoder.0.band_convs.0.weight'])
    assert torch.equal(s['bottleneck.embed'][:4], d['bottleneck.embed'])
    assert torch.equal(s['bottleneck.contract.weight'], d['bottleneck.contract.weight'])


def test_demix_with_the_fixed_window():
    model = tiny()
    config = ConfigDict({
        'audio': {'chunk_size': 44100},
        'inference': {'num_overlap': 2, 'batch_size': 2},
        'training': {'instruments': SOURCES, 'use_amp': False},
    })
    mix = (np.random.RandomState(0).randn(2, 100_003) * 0.1).astype(np.float32)  # not a multiple of the window
    out = model_utils.demix(config, model, mix, 'cpu', 'deformer')
    assert sorted(out) == sorted(SOURCES)
    assert all(v.shape == mix.shape and np.isfinite(v).all() for v in out.values())


def test_shipped_configs_are_plain_yaml():
    for name in ('s', 'm', 'paper'):
        with open(f'configs/config_deformer_{name}.yaml') as f:
            cfg = yaml.safe_load(f)
        model = build_deformer(cfg['model'])  # DeFormerConfig fields + the two inference-memory options
        assert isinstance(model, DeFormerLowMem) and model.slots_per_decode and model.attention_chunk_rows


@pytest.mark.parametrize('slots_per_decode,rows', [(1, 4), (3, 7), (None, None)])
def test_low_memory_inference_matches_upstream(slots_per_decode, rows):
    upstream = tiny()
    lowmem = DeFormerLowMem(upstream.cfg, slots_per_decode=slots_per_decode, attention_chunk_rows=rows).eval()
    lowmem.load_state_dict(upstream.state_dict())
    assert list(lowmem.state_dict()) == list(upstream.state_dict())
    mix = torch.randn(2, 2, 44100) * 0.1
    with torch.no_grad():
        assert torch.allclose(lowmem(mix), upstream(mix), atol=1e-5)
    # training and the additivity probe keep the upstream forward
    lowmem.train()
    upstream.train()
    torch.manual_seed(1)
    a = lowmem(mix, additivity_mask=torch.ones(2, 4))
    torch.manual_seed(1)
    b = upstream(mix, additivity_mask=torch.ones(2, 4))
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
