import numpy as np
import pytest
import soundfile as sf
from ml_collections import ConfigDict

from utils import dataset as dataset_module


def make_tracks(root):
    """"other" is in every track and therefore skipped, each further stem is in one of three tracks."""
    for i, stem in enumerate(['vocals', 'drums', 'piano']):
        track = root / f'song{i}'
        track.mkdir(parents=True)
        for name in (stem, 'other'):
            sf.write(track / f'{name}.wav', np.full((512, 2), 0.1), 8000)


def load(root, instruments):
    config = ConfigDict({
        'training': {'instruments': instruments, 'batch_size': 1, 'num_steps': 1, 'read_metadata_procs': 1},
        'audio': {'chunk_size': 256, 'min_mean_abs': 0},
    })
    return dataset_module.MSSDataset(
        config, [str(root)], str(root / 'metadata.pkl'), dataset_type=7, verbose=False)


@pytest.mark.parametrize('second_root, instruments', [
    ('b', ['vocals', 'drums', 'other']),  # other tracks, same number of them
    ('a', ['vocals', 'drums', 'piano', 'other']),  # same tracks, other instruments
])
def test_type7_class_cache_follows_tracks_and_instruments(tmp_path, monkeypatch, second_root, instruments):
    monkeypatch.chdir(tmp_path)  # the cache is written to the working directory
    make_tracks(tmp_path / 'a')
    make_tracks(tmp_path / 'b')
    load(tmp_path / 'a', ['vocals', 'drums', 'other'])

    dataset = load(tmp_path / second_root, instruments)

    assert set(dataset.class_to_tracks) == {'vocals', 'drums', 'piano'} & set(instruments)
    for tracks in dataset.class_to_tracks.values():
        assert all(track.startswith(str(tmp_path / second_root)) for track in tracks)
