import os
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from ml_collections import ConfigDict

import inference
from utils.settings import parse_args_inference


class TestInferenceInputFolder(unittest.TestCase):
    def run_folder(self, input_folder, store_dir, **extra_args):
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
            **extra_args,
        })

        def separate(config, model, mix, *args, **kwargs):
            return {'vocals': mix * 0.5}

        with patch.object(inference, 'bigshifts_wrapper', separate):
            inference.run_folder(Mock(), args, config, 'cpu', verbose=True)

    def separate_tracks(self, tracks, **extra_args):
        with tempfile.TemporaryDirectory() as root:
            input_folder = Path(root) / 'in'
            store_dir = Path(root) / 'out'
            for name, level in tracks.items():
                path = input_folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if level is None:
                    path.touch()
                else:
                    sf.write(path, np.full((441, 2), level), 44100)

            self.run_folder(str(input_folder), str(store_dir), **extra_args)
            return {path.relative_to(store_dir).as_posix(): sf.read(path)[0][0, 0] for path in store_dir.rglob('*.wav')}

    def test_only_repeated_names_keep_their_input_directories(self):
        tracks = {'cd1/01.wav': 0.25, 'cd2/01.wav': 0.5, 'cd2/02.wav': 0.75}
        expected = {'cd1/01/vocals.wav': 0.125, 'cd2/01/vocals.wav': 0.25, '02/vocals.wav': 0.375}
        self.assertEqual(self.separate_tracks(tracks), expected)

    def test_non_audio_file_does_not_change_the_output_path(self):
        tracks = {'cd1/song.wav': 0.25, 'cd1/song.txt': None}
        self.assertEqual(self.separate_tracks(tracks), {'song/vocals.wav': 0.125})

    def test_same_name_in_two_formats(self):
        tracks = {'cd/song.wav': 0.25, 'cd/song.flac': 0.5}
        expected = {'cd/song_wav/vocals.wav': 0.125, 'cd/song_flac/vocals.wav': 0.25}
        self.assertEqual(self.separate_tracks(tracks), expected)

    def test_extension_suffix_does_not_overwrite_a_unique_track(self):
        tracks = {'song.wav': 0.25, 'song.flac': 0.5, 'song_wav.wav': 0.75}
        outputs = self.separate_tracks(tracks)
        self.assertEqual(outputs['song_wav/vocals.wav'], 0.375)
        self.assertCountEqual(outputs.values(), [0.125, 0.25, 0.375])

    def test_case_only_difference(self):
        tracks = {'cd1/Song.wav': 0.25, 'cd2/song.wav': 0.5}
        expected = {'cd1/Song/vocals.wav': 0.125, 'cd2/song/vocals.wav': 0.25}
        self.assertEqual(self.separate_tracks(tracks), expected)

    def test_explicit_template_is_used_as_given(self):
        tracks = {'cd1/01.wav': 0.25, 'cd2/01.wav': 0.5}
        template = '{dir_name}/{file_name}-{instr}'
        expected = {'cd1/01-vocals.wav': 0.125, 'cd2/01-vocals.wav': 0.25}
        self.assertEqual(self.separate_tracks(tracks, filename_template=template), expected)

    def test_explicit_flat_template_warns_and_finishes_the_batch(self):
        tracks = {
            'cd1/01.wav': 0.125,
            'cd1/02.wav': 0.25,
            'cd2/01.wav': 0.375,
            'cd2/02.wav': 0.5,
            'cd3/01.wav': 0.625,
            'cd3/09.wav': 0.75,
        }
        with patch('sys.stdout', new_callable=StringIO) as log:
            outputs = self.separate_tracks(tracks, filename_template='{file_name}/{instr}')
        self.assertEqual(outputs, {'01/vocals.wav': 0.3125, '02/vocals.wav': 0.25, '09/vocals.wav': 0.375})
        warnings = log.getvalue()
        self.assertEqual(warnings.count('Warning:'), 3)
        self.assertEqual(warnings.count(os.path.join('01', 'vocals.wav')), 2)
        self.assertEqual(warnings.count(os.path.join('02', 'vocals.wav')), 1)
        self.assertIn('{dir_name}', warnings)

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
