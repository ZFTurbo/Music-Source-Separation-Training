import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict

import inference
from utils.settings import parse_args_inference

CONFIG = {
    'audio': {'sample_rate': 1000},
    'inference': {},
    'training': {'instruments': ['vocals', 'bass', 'piano']},
}
PARTS = {'vocals': 0.5, 'bass': 0.25, 'piano': 0.125}


class TestInferenceRemoveFirst(unittest.TestCase):
    def run_folder(self, **extra_args):
        """ returns the written stems, compared with the mixture, and the number of separations """
        separate = Mock(side_effect=lambda config, model, mix, *args, **kwargs: {k: mix * v for k, v in PARTS.items()})
        with tempfile.TemporaryDirectory() as root:
            input_folder, store_dir = os.path.join(root, 'input'), os.path.join(root, 'out')
            os.makedirs(input_folder)
            sf.write(os.path.join(input_folder, 'song.wav'), np.full((100, 2), 0.5), 1000, subtype='FLOAT')
            args = parse_args_inference({
                'model_type': 'mdx23c', 'input_folder': input_folder, 'store_dir': store_dir,
                'disable_detailed_pbar': True, **extra_args,
            })
            with patch.object(inference, 'bigshifts_wrapper', separate), \
                    patch('utils.model_utils.bigshifts_wrapper', separate):
                inference.run_folder(Mock(), args, ConfigDict(CONFIG), 'cpu', verbose=True)
            song = os.path.join(store_dir, 'song')
            stems = {name[:-4]: float(sf.read(os.path.join(song, name))[0].mean()) / 0.5 for name in os.listdir(song)}
            return stems, separate.call_count

    def test_other_instruments_are_separated_from_what_is_left(self):
        self.assertEqual(self.run_folder(), (PARTS, 1))
        stems, count = self.run_folder(remove_first=['vocals'])
        self.assertEqual(stems, {'vocals': 0.5, 'bass': 0.125, 'piano': 0.0625})
        self.assertEqual(count, 2)
        stems, _ = self.run_folder(remove_first=['vocals', 'bass'], instruments=['piano'])
        self.assertEqual(stems, {'piano': 0.03125})

    def test_with_the_other_options(self):
        stems, count = self.run_folder(remove_first=['vocals'], use_tta=True)
        self.assertEqual(count, 6)
        for name, expected in {'vocals': 0.5, 'bass': 0.125, 'piano': 0.0625}.items():
            self.assertAlmostEqual(stems[name], expected, places=6)
        stems, _ = self.run_folder(remove_first=['bass'], extract_instrumental=True)
        self.assertEqual(stems['instrumental'], 1 - 0.75 * 0.5)

    def test_wrong_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown instruments: \\['drums'\\]"):
            self.run_folder(remove_first=['drums'])
        with self.assertRaisesRegex(ValueError, 'No instrument is left'):
            self.run_folder(remove_first=['piano', 'vocals', 'bass'])

    def test_names_are_checked_before_loading_the_checkpoint(self):
        load = Mock()
        with patch.object(inference, 'get_model_from_config', return_value=(Mock(), ConfigDict(CONFIG))), \
                patch.object(inference.torch, 'load', load), self.assertRaisesRegex(ValueError, 'drums'):
            inference.proc_folder({'model_type': 'mdx23c', 'config_path': 'unused.yaml', 'force_cpu': True,
                                   'start_check_point': 'unused.ckpt', 'remove_first': ['drums']})
        load.assert_not_called()

    def test_command_line(self):
        with patch.object(sys, 'argv', ['inference.py', '--remove_first', 'vocals', 'bass']):
            self.assertEqual(parse_args_inference(None).remove_first, ['vocals', 'bass'])


if __name__ == '__main__':
    unittest.main()
