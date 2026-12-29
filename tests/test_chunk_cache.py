import pickle
import random

import numpy as np
import pytest
import soundfile as sf
from ml_collections import ConfigDict

from utils import dataset as dataset_module


@pytest.fixture
def chunk_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_module.multiprocessing, 'cpu_count', lambda: 1)
    monkeypatch.setattr(random, 'choice', random.Random(0).choice)
    config = ConfigDict({
        'training': {'instruments': ['vocals'], 'target_instrument': None, 'batch_size': 1,
                     'num_steps': 1, 'num_epochs': 8, 'read_metadata_procs': 1,
                     'precompute_chunks': True, 'precompute_batch_for_chunks': 8},
        'audio': {'chunk_size': 256, 'min_mean_abs': 0.01},
    })
    for folder, level in [('A', 0.25), ('B', 0.5)]:
        track = tmp_path / folder / 'song'
        track.mkdir(parents=True)
        sf.write(track / 'vocals.wav', np.full((512, 2), level, dtype='float32'), 8000)

    def build(dataset_type, *folders):
        return dataset_module.MSSDataset(config, [str(tmp_path / f) for f in folders],
                                         str(tmp_path / 'metadata.pkl'), dataset_type=dataset_type)

    return build, config


@pytest.mark.parametrize('dataset_type', [4, 5, 6])
def test_changed_tracks_rebuild_chunks(tmp_path, chunk_dataset, dataset_type):
    build, _ = chunk_dataset
    build(dataset_type, 'A')
    both = build(dataset_type, 'A', 'B')
    paths = {str(tmp_path / folder / 'song') for folder in ['A', 'B']}
    assert {path for path, _ in both.metadata} == paths
    assert {path for path, _ in both.chunks_metadata} == paths

    only_b = build(dataset_type, 'B')
    assert {path for path, _ in only_b.chunks_metadata} == {str(tmp_path / 'B' / 'song')}
    stems, mix = only_b[0]
    assert stems.abs().mean() == mix.abs().mean() == 0.5


@pytest.mark.parametrize('dataset_type', [4, 5, 6])
def test_legacy_chunks_rebuild_once(tmp_path, chunk_dataset, dataset_type, monkeypatch):
    build, _ = chunk_dataset
    build(dataset_type, 'A')
    cache = tmp_path / 'metadata_chunks.pkl'
    old = pickle.loads(cache.read_bytes())
    for key in ['tracks', 'num_precompute_chunks']:
        old['config'].pop(key, None)
    old['chunks_metadata'] = []
    cache.write_bytes(pickle.dumps(old))

    rebuilt = build(dataset_type, 'A')
    assert rebuilt.chunks_metadata
    monkeypatch.setattr(sf, 'read', lambda *args, **kwargs: pytest.fail('recomputed chunks'))
    assert build(dataset_type, 'A').chunks_metadata == rebuilt.chunks_metadata


@pytest.mark.parametrize('dataset_type', [4, 5, 6])
def test_unchanged_tracks_reuse_chunks(tmp_path, chunk_dataset, dataset_type, monkeypatch):
    build, config = chunk_dataset
    chunks = build(dataset_type, 'A', 'B').chunks_metadata
    monkeypatch.setattr(sf, 'read', lambda *args, **kwargs: pytest.fail('recomputed chunks'))
    if dataset_type == 5:
        config.training.num_precompute_chunks = 3  # not used by type 5
    (tmp_path / 'metadata.pkl').unlink()  # it would keep the old track order
    assert build(dataset_type, 'B', 'A').chunks_metadata == chunks


def test_changed_chunk_count_rebuilds_chunks(chunk_dataset):
    build, config = chunk_dataset
    assert len(build(4, 'A').chunks_metadata) == 8
    config.training.num_precompute_chunks = 3
    assert len(build(4, 'A').chunks_metadata) == 3


def test_changed_track_length_rebuilds_chunks(tmp_path, chunk_dataset):
    build, _ = chunk_dataset
    assert len(build(5, 'A')) == 3
    (tmp_path / 'metadata.pkl').unlink()
    sf.write(tmp_path / 'A/song/vocals.wav', np.ones((1024, 2), dtype='float32'), 8000)
    assert len(build(5, 'A')) == 7
