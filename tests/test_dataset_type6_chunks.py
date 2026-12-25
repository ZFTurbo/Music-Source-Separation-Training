import numpy as np
import pytest
import soundfile as sf
from ml_collections import ConfigDict

from utils import dataset as dataset_module


@pytest.mark.parametrize('has_mixture', [True, False])
def test_type6_precomputed_chunk_returns_mix_from_same_offset(tmp_path, monkeypatch, has_mixture):
    monkeypatch.setattr(dataset_module.multiprocessing, 'cpu_count', lambda: 1)
    ramp = np.repeat(np.arange(1024, dtype=np.float32)[:, None] / 8192, 2, axis=1)
    track = tmp_path / 'data' / 'song'
    track.mkdir(parents=True)
    scales = {'vocals': 1, 'other': 2}
    if has_mixture:
        scales['mixture'] = 5  # differs from the sum of the stems
    for name, scale in scales.items():
        sf.write(track / f'{name}.wav', scale * ramp, 8000, subtype='FLOAT')
    config = ConfigDict({
        'training': {'instruments': ['vocals', 'other'], 'target_instrument': None,
                     'batch_size': 1, 'num_steps': 1, 'num_epochs': 1, 'read_metadata_procs': 1,
                     'precompute_chunks': True, 'num_precompute_chunks': 1,
                     'precompute_batch_for_chunks': 1},
        'audio': {'chunk_size': 256, 'min_mean_abs': 1e-6},
        'augmentations': {'enable': False},
    })
    dataset = dataset_module.MSSDataset(
        config, [str(track.parent)], str(tmp_path / 'metadata.pkl'), dataset_type=6, verbose=False)
    dataset.chunks_metadata = [(str(track), 100)]

    stems, mix = dataset[0]

    chunk = ramp[100:356].T
    np.testing.assert_array_equal(stems.numpy(), np.stack([chunk, 2 * chunk]))
    np.testing.assert_array_equal(mix.numpy(), (5 if has_mixture else 3) * chunk)
