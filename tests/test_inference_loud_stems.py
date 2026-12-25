import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict

import inference
from utils.settings import parse_args_inference


class TestInferenceLoudStems(unittest.TestCase):
    def run_folder(self, **extra_args):
        config = ConfigDict({
            'audio': {'sample_rate': 44100},
            'inference': {},
            'training': {'instruments': ['vocals', 'bass']},
        })
        with tempfile.TemporaryDirectory() as root:
            input_folder = os.path.join(root, 'input')
            os.makedirs(input_folder)
            mix = np.full((441, 2), 0.25, dtype=np.float32)
            sf.write(os.path.join(input_folder, 'song.wav'), mix, 44100, subtype='FLOAT')
            store_dir = os.path.join(root, 'out')
            args = parse_args_inference({
                'model_type': 'mdx23c',
                'input_folder': input_folder,
                'store_dir': store_dir,
                'disable_detailed_pbar': True,
                **extra_args,
            })

            def separate(config, model, mix, *args, **kwargs):
                return {'vocals': mix * 6, 'bass': mix * 2}  # peaks 1.5 and 0.5

            with patch.object(inference, 'bigshifts_wrapper', separate):
                inference.run_folder(Mock(), args, config, 'cpu', verbose=True)

            written = {}
            for name in os.listdir(os.path.join(store_dir, 'song')):
                path = os.path.join(store_dir, 'song', name)
                written[name] = (sf.info(path).subtype, float(np.abs(sf.read(path)[0]).max()))
            return written

    def test_loud_stem_keeps_peak_with_flac_output(self):
        for pcm_type in ['PCM_16', 'PCM_24']:
            with self.subTest(pcm_type=pcm_type):
                written = self.run_folder(flac_file=True, pcm_type=pcm_type)
                self.assertEqual(written, {'vocals.wav': ('FLOAT', 1.5), 'bass.flac': (pcm_type, 0.5)})

    def test_pcm_type_without_flac_file_writes_wav(self):
        for pcm_type in ['PCM_16', 'PCM_24']:
            with self.subTest(pcm_type=pcm_type):
                written = self.run_folder(pcm_type=pcm_type)
                self.assertEqual(written, {'vocals.wav': ('FLOAT', 1.5), 'bass.wav': (pcm_type, 0.5)})

    def test_default_output_stays_float_wav(self):
        self.assertEqual(self.run_folder(), {'vocals.wav': ('FLOAT', 1.5), 'bass.wav': ('FLOAT', 0.5)})


if __name__ == '__main__':
    unittest.main()
