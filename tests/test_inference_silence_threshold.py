import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict

import inference
from utils.audio_utils import silence_inaudible_parts
from utils.settings import parse_args_inference

RATE = 1000


def noise(*levels):
    """ stereo noise, with one level in dB per second """
    gain = 10 ** (np.repeat(levels, RATE) / 20)
    return (np.random.default_rng(0).choice([-1, 1], (2, len(gain))) * gain).astype(np.float32)


class TestSilenceInaudibleParts(unittest.TestCase):
    def silence(self, stem, mix, threshold=40):
        return silence_inaudible_parts(stem, mix, RATE, threshold)

    def test_faint_part_is_silent_and_the_rest_unchanged(self):
        mix, stem = noise(*[0] * 10), noise(-10, -10, -60, -60, -60, -60, -60, -10, -10, -10)
        result = self.silence(stem, mix)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result[:, 2150:6850], 0)
        # the fades are inside the faint part
        np.testing.assert_array_equal(result[:, :2050], stem[:, :2050])
        np.testing.assert_array_equal(result[:, 6950:], stem[:, 6950:])
        self.assertTrue((np.abs(result) <= np.abs(stem)).all())
        self.assertLess(np.abs(np.diff(np.abs(result[0, 2000:2300]))).max(), 2e-5)

    def test_faint_part_at_the_start_and_at_the_end(self):
        stem = noise(-60, -60, -60, -60, -10, -60, -60, -60, -60)
        result = self.silence(stem, noise(*[0] * 9))
        self.assertEqual(np.abs(result[:, :3850]).max(), 0)
        self.assertEqual(np.abs(result[:, 5150:]).max(), 0)
        np.testing.assert_array_equal(result[:, 3950:5050], stem[:, 3950:5050])

    def test_quiet_music_is_kept(self):
        # a quiet solo, 60 dB below the loud part of the song
        levels = (0, 0, -60, -60, -60, -60, -60, 0)
        stem = noise(*levels)
        self.assertIs(self.silence(stem, noise(*levels)), stem)

    def test_short_part_is_kept(self):
        stem = noise(-10, -60, -60, -10)
        self.assertIs(self.silence(stem, noise(0, 0, 0, 0)), stem)

    def test_threshold(self):
        mix, stem = noise(*[0] * 5), noise(*[-45] * 5)
        self.assertEqual(np.abs(self.silence(stem, mix, 40)).max(), 0)
        self.assertIs(self.silence(stem, mix, 50), stem)

    def test_silence_and_very_short_files(self):
        for length in (1, 99, 100, 150, 250, 5000):
            with self.subTest(length=length):
                nothing = np.zeros((2, length), dtype=np.float32)
                np.testing.assert_array_equal(self.silence(nothing, nothing), nothing)
                np.testing.assert_array_equal(self.silence(nothing, nothing + 0.5), nothing)
                np.testing.assert_array_equal(self.silence(nothing + 0.5, nothing + 0.5), nothing + 0.5)


class TestInferenceSilenceThreshold(unittest.TestCase):
    def run_folder(self, **extra_args):
        config = ConfigDict({
            'audio': {'sample_rate': RATE},
            'inference': {},
            'training': {'instruments': ['vocals', 'bass']},
        })
        with tempfile.TemporaryDirectory() as root:
            input_folder, store_dir = os.path.join(root, 'input'), os.path.join(root, 'out')
            os.makedirs(input_folder)
            sf.write(os.path.join(input_folder, 'song.wav'), noise(*[-10] * 5).T, RATE, subtype='FLOAT')
            args = parse_args_inference({
                'model_type': 'mdx23c', 'input_folder': input_folder, 'store_dir': store_dir,
                'disable_detailed_pbar': True, **extra_args,
            })

            def separate(config, model, mix, *args, **kwargs):
                return {'vocals': mix * 0.5, 'bass': mix * 0.001}

            with patch.object(inference, 'bigshifts_wrapper', separate):
                inference.run_folder(Mock(), args, config, 'cpu', verbose=True)
            song = os.path.join(store_dir, 'song')
            return {name[:-4]: sf.read(os.path.join(song, name), dtype='float32')[0] for name in os.listdir(song)}

    def test_option(self):
        everything = self.run_folder()
        self.assertGreater(np.abs(everything['bass']).max(), 0)
        result = self.run_folder(silence_threshold=40)
        np.testing.assert_array_equal(result['vocals'], everything['vocals'])
        np.testing.assert_array_equal(result['bass'], 0)

    def test_command_line(self):
        with patch.object(sys, 'argv', ['inference.py', '--silence_threshold', '40']):
            self.assertEqual(parse_args_inference(None).silence_threshold, 40)
        with patch.object(sys, 'argv', ['inference.py']):
            self.assertIsNone(parse_args_inference(None).silence_threshold)

    def test_threshold_must_be_positive(self):
        for value in ('-35', '0', 'nan'):
            with self.subTest(value=value):
                with patch.object(sys, 'argv', ['inference.py', '--silence_threshold', value]):
                    with self.assertRaisesRegex(ValueError, 'must be greater than 0'):
                        parse_args_inference(None)
                with self.assertRaisesRegex(ValueError, 'must be greater than 0'):
                    parse_args_inference({'silence_threshold': float(value)})


if __name__ == '__main__':
    unittest.main()
