import csv

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict

from utils.dataset import MSSDataset


def test_all_csv_files_are_used(tmp_path):
    tracks, csv_files = [], []
    for name, frames in (('first', 100), ('second', 200)):
        tracks.append((str(tmp_path / f'{name}.wav'), frames))
        sf.write(tracks[-1][0], np.zeros((frames, 2), dtype='float32'), 8000)
        csv_files.append(str(tmp_path / f'{name}.csv'))
        with open(csv_files[-1], 'w', newline='') as f:
            csv.writer(f).writerows([['instrum', 'path'], ['vocals', tracks[-1][0]]])
    config = ConfigDict({
        'training': {'instruments': ['vocals'], 'batch_size': 1, 'num_steps': 1, 'read_metadata_procs': 1},
        'audio': {'chunk_size': 50, 'min_mean_abs': 0.0},
    })

    for _ in range(2):  # without and with the metadata cache
        dataset = MSSDataset(config, csv_files, str(tmp_path / 'metadata.pkl'), dataset_type=3, verbose=False)
        assert [tuple(item) for item in dataset.metadata['vocals']] == tracks
