import argparse

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from ml_collections import ConfigDict

import valid


class HalfGain(torch.nn.Module):
    def forward(self, x):
        return torch.stack([x * 0.5, x * 0.5], 1)


class CpuTorch:
    """Stands in for torch inside valid.py so that cuda:<rank> maps to the CPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def device(self, *args):
        return torch.device('cpu')


def test_ddp_validation_skips_tracks_without_a_stem(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for i in range(4):
        track = tmp_path / f't{i}'
        track.mkdir()
        vocals, drums = rng.uniform(-0.3, 0.3, (2, 2000, 2))
        sf.write(track / 'mixture.wav', vocals + drums, 44100, subtype='FLOAT')
        sf.write(track / 'vocals.wav', vocals, 44100, subtype='FLOAT')
        if i < 2:
            sf.write(track / 'drums.wav', drums, 44100, subtype='FLOAT')
    config = ConfigDict({
        'audio': {'sample_rate': 44100, 'chunk_size': 1000},
        'training': {'instruments': ['vocals', 'drums'], 'use_amp': False},
        'inference': {'num_overlap': 2, 'batch_size': 1},
    })
    args = argparse.Namespace(valid_path=[str(tmp_path)], metrics=['sdr'], model_type='mdx23c',
                              store_dir='', use_tta=False)
    expected_avg, expected = valid.valid(HalfGain(), args, config, 'cpu')

    dist.init_process_group('gloo', store=dist.FileStore(str(tmp_path / 'store'), 1), rank=0, world_size=1)
    try:
        monkeypatch.setattr(valid, 'torch', CpuTorch())
        avg, all_metrics = valid.valid_multi_gpu(HalfGain(), args, config, [0])
    finally:
        dist.destroy_process_group()

    assert len(all_metrics['sdr']['drums']) == 2
    for instr in ['vocals', 'drums']:
        np.testing.assert_allclose(sorted(all_metrics['sdr'][instr]), sorted(expected['sdr'][instr]))
    np.testing.assert_allclose(avg['sdr'], expected_avg['sdr'])
