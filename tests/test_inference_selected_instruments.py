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


class TestInferenceSelectedInstruments(unittest.TestCase):
    def run_folder(self, selected_instruments, **extra_args):
        config = ConfigDict({
            'audio': {'sample_rate': 44100},
            'inference': {},
            'training': {'instruments': ['vocals', 'bass', 'drums']},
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
                return {instr: mix * 0.25 for instr in config.training.instruments}

            with patch.object(inference, 'bigshifts_wrapper', separate):
                inference.run_folder(
                    Mock(), args, config, 'cpu', verbose=True, selected_instruments=selected_instruments
                )
            return sorted(os.listdir(os.path.join(store_dir, 'song')))

    def test_writes_all_instruments_by_default(self):
        self.assertEqual(self.run_folder(None), ['bass.wav', 'drums.wav', 'vocals.wav'])

    def test_writes_only_selected_instruments(self):
        self.assertEqual(self.run_folder(['drums', 'vocals']), ['drums.wav', 'vocals.wav'])

    def test_selects_extracted_instrumental(self):
        written = self.run_folder(['instrumental'], extract_instrumental=True)
        self.assertEqual(written, ['instrumental.wav'])

    def test_rejects_unknown_instrument(self):
        message = "Unknown instruments: \\['guitar'\\]. Available: \\['vocals', 'bass', 'drums'\\]"
        with self.assertRaisesRegex(ValueError, message):
            self.run_folder(['vocals', 'guitar'])
        with self.assertRaisesRegex(ValueError, "Unknown instruments: \\['instrumental'\\]"):
            self.run_folder(['instrumental'])

    def test_cli_option(self):
        with patch.object(sys, 'argv', ['inference.py', '--instruments', 'vocals', 'bass']):
            self.assertEqual(parse_args_inference(None).instruments, ['vocals', 'bass'])
        with patch.object(sys, 'argv', ['inference.py']):
            self.assertIsNone(parse_args_inference(None).instruments)

    def test_reads_selection_from_args(self):
        # Library callers that build args with 'instruments' and call run_folder directly
        self.assertEqual(self.run_folder(None, instruments=['bass']), ['bass.wav'])

    def test_proc_folder_rejects_unknown_instrument_before_loading_checkpoint(self):
        config = ConfigDict({
            'audio': {'sample_rate': 44100},
            'inference': {},
            'training': {'instruments': ['vocals', 'bass', 'drums']},
        })
        load = Mock()
        with patch.object(inference, 'get_model_from_config', return_value=(Mock(), config)), \
                patch.object(inference.torch, 'load', load):
            with self.assertRaisesRegex(ValueError, "Unknown instruments: \\['guitar'\\]"):
                inference.proc_folder({
                    'model_type': 'mdx23c',
                    'config_path': 'unused.yaml',
                    'start_check_point': 'unused.ckpt',
                    'force_cpu': True,
                    'instruments': ['guitar'],
                })
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
