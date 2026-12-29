import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict
from omegaconf import OmegaConf

import inference
from utils.settings import parse_args_inference


class TestInferenceMonoInput(unittest.TestCase):
    def separated_channels(self, config):
        with tempfile.TemporaryDirectory() as root:
            input_folder = os.path.join(root, 'input')
            os.makedirs(input_folder)
            sf.write(os.path.join(input_folder, 'song.wav'), np.zeros(441), 44100)
            args = parse_args_inference({
                'model_type': 'htdemucs',
                'input_folder': input_folder,
                'store_dir': os.path.join(root, 'out'),
                'disable_detailed_pbar': True,
            })
            channels = []

            def separate(config, model, mix, *args, **kwargs):
                channels.append(mix.shape[0])
                return {'vocals': mix}

            with patch.object(inference, 'bigshifts_wrapper', separate):
                inference.run_folder(Mock(), args, config, 'cpu', verbose=True)
            return channels

    def test_channel_count_comes_from_config(self):
        cases = [
            ({}, {'channels': 2}, 2),
            ({}, {'channels': 1}, 1),
            ({}, {}, 1),
            ({'num_channels': 2}, {}, 2),
            ({'num_channels': 1}, {'channels': 2}, 1),
        ]
        for audio, training, expected in cases:
            for make_config in [ConfigDict, OmegaConf.create]:
                with self.subTest(audio=audio, training=training, config=make_config):
                    config = make_config({
                        'audio': {'sample_rate': 44100, **audio},
                        'inference': {},
                        'training': {'instruments': ['vocals'], **training},
                    })
                    self.assertEqual(self.separated_channels(config), [expected])


if __name__ == '__main__':
    unittest.main()
