import argparse
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch
from ml_collections import ConfigDict
from omegaconf import OmegaConf

from valid import process_audio_files


class HalfModel(torch.nn.Module):
    """ returns a half of the mixture for every stem and remembers the number of channels """

    def __init__(self):
        super().__init__()
        self.channels = []

    def forward(self, x):
        self.channels.append(x.shape[1])
        return torch.stack([x * 0.5, x * 0.5], dim=1)


class TestValidationMonoInput(unittest.TestCase):
    def validate(self, mix_channels, stem_channels, audio=None, training=None, make_config=ConfigDict):
        config = make_config({
            'audio': {'chunk_size': 400, 'sample_rate': 8000, **(audio or {})},
            'inference': {'num_overlap': 2, 'batch_size': 1},
            'training': {'instruments': ['vocals', 'other'], 'target_instrument': None, 'use_amp': False,
                         **(training or {})},
        })
        rng = np.random.default_rng(0)
        stems = {instr: 0.1 * rng.standard_normal(1000) for instr in config.training.instruments}
        model = HalfModel()
        with tempfile.TemporaryDirectory() as root:
            for name, data, channels in [
                ('mixture', sum(stems.values()), mix_channels),
                *((instr, data, stem_channels) for instr, data in stems.items()),
            ]:
                sf.write(os.path.join(root, f'{name}.wav'), np.stack([data] * channels, axis=-1), 8000, subtype='FLOAT')
            args = argparse.Namespace(metrics=['sdr'], model_type='mdx23c', extension='wav')
            metrics = process_audio_files(
                [os.path.join(root, 'mixture.wav')], model, args, config, torch.device('cpu'), False, False
            )
        self.assertEqual(len(set(model.channels)), 1)
        return model.channels[0], [metrics['sdr'][instr][0] for instr in config.training.instruments]

    def test_mono_files_give_the_same_metrics_as_stereo(self):
        for audio, training in [({'num_channels': 2}, {}), ({}, {'channels': 2})]:
            for make_config in [ConfigDict, OmegaConf.create]:
                expected = self.validate(2, 2, audio, training, make_config)
                self.assertEqual(expected[0], 2)
                for mix_channels, stem_channels in [(1, 1), (1, 2), (2, 1)]:
                    with self.subTest(audio=audio, config=make_config, mix=mix_channels, stems=stem_channels):
                        channels, sdr = self.validate(mix_channels, stem_channels, audio, training, make_config)
                        self.assertEqual(channels, 2)
                        np.testing.assert_allclose(sdr, expected[1], rtol=1e-6)

    def test_mono_model_gets_mono_files(self):
        self.assertEqual(self.validate(1, 1, {'num_channels': 1}, {'channels': 2})[0], 1)
        self.assertEqual(self.validate(1, 1)[0], 1)


if __name__ == '__main__':
    unittest.main()
