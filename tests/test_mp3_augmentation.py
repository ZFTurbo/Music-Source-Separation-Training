"""MP3 augmentation must work with the installed audiomentations and keep the audio in sync."""
from pathlib import Path

import audiomentations as AU
import numpy as np
import pytest
import torch
import yaml
from ml_collections import ConfigDict

from utils.dataset import MSSDataset

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / 'configs').rglob('*.yaml')
                 if 'mp3_compression' in path.read_text(encoding='utf-8'))
BACKENDS = ['fast-mp3-augment', 'lameenc']  # "lameenc" is what older configs ask for


def make_dataset(augmentations):
    dataset = MSSDataset.__new__(MSSDataset)
    dataset.config = ConfigDict({'augmentations': augmentations, 'training': {'target_instrument': None}})
    dataset.dataset_type = 1
    dataset.aug = True
    return dataset


def noise(*shape):
    return np.random.default_rng(0).normal(0, 0.1, shape).astype(np.float32)


def delay(reference, audio):
    size = 2 * reference.shape[-1]
    spectrum = np.conj(np.fft.rfft(reference[0], size)) * np.fft.rfft(audio[0], size)
    shift = int(np.argmax(np.fft.irfft(spectrum, size)))
    return shift if shift < size // 2 else shift - size


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('bitrate', [32, 320])
def test_stem_compression_keeps_shape_and_timing(backend, bitrate):
    dataset = make_dataset({'all': {
        'mp3_compression': 1.0,
        'mp3_compression_min_bitrate': bitrate,
        'mp3_compression_max_bitrate': bitrate,
        'mp3_compression_backend': backend,
    }})
    source = noise(2, 44100)

    result = dataset.augm_data(source.copy(), 'vocals')

    assert result.shape == source.shape
    assert not np.array_equal(result, source)
    assert delay(source, result) == 0


@pytest.mark.parametrize('backend', BACKENDS)
def test_compressed_mixture_stays_in_sync_with_stems(backend):
    dataset = make_dataset({
        'mp3_compression_on_mixture': 1.0,
        'mp3_compression_on_mixture_bitrate_min': 32,
        'mp3_compression_on_mixture_bitrate_max': 320,
        'mp3_compression_on_mixture_backend': backend,
    })
    dataset.load_random_mix = lambda: torch.from_numpy(noise(2, 2, 44100))

    stems, mix = dataset[0]

    clean = stems.sum(0)
    assert mix.shape == clean.shape
    assert not torch.equal(mix, clean)
    assert delay(clean.numpy(), mix.numpy()) == 0


@pytest.mark.parametrize('name', CONFIGS)
def test_shipped_config_uses_supported_backend(name):
    augmentations = yaml.load((ROOT / name).read_text(encoding='utf-8'), Loader=yaml.FullLoader)['augmentations']
    blocks = [augmentations] + [value for value in augmentations.values() if isinstance(value, dict)]
    backends = {value for block in blocks for key, value in block.items()
                if key.startswith('mp3_compression') and key.endswith('_backend')}

    assert backends
    for backend in backends:
        AU.Mp3Compression(backend=backend)
