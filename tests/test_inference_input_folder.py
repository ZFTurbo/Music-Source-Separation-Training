import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict

import inference
from utils.settings import parse_args_inference


class TestInferenceInputFolder(unittest.TestCase):
    def run_folder(self, input_folder, store_dir):
        config = ConfigDict({
            'audio': {'sample_rate': 44100},
            'inference': {},
            'training': {'instruments': ['vocals']},
        })
        args = parse_args_inference({
            'model_type': 'mdx23c',
            'input_folder': input_folder,
            'store_dir': store_dir,
            'disable_detailed_pbar': True,
        })

        def separate(config, model, mix, *args, **kwargs):
            return {'vocals': mix * 0.5}

        with patch.object(inference, 'bigshifts_wrapper', separate):
            inference.run_folder(Mock(), args, config, 'cpu', verbose=True)

    def test_input_folder_with_glob_metacharacters(self):
        # Album folders are often named like "Artist - Album [2024]";
        # the folder name must not be interpreted as a glob pattern.
        with tempfile.TemporaryDirectory() as root:
            input_folder = os.path.join(root, '[2024] Album')
            os.makedirs(os.path.join(input_folder, 'CD1'))
            mix = np.full((441, 2), 0.25, dtype=np.float32)
            sf.write(os.path.join(input_folder, 'CD1', 'song.wav'), mix, 44100, subtype='FLOAT')
            store_dir = os.path.join(root, 'out')

            self.run_folder(input_folder, store_dir)

            output, sr = sf.read(os.path.join(store_dir, 'song', 'vocals.wav'), dtype='float32')
            self.assertEqual(sr, 44100)
            np.testing.assert_allclose(output, mix * 0.5)


if __name__ == '__main__':
    unittest.main()
