import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ml_collections import ConfigDict

import inference
from utils import model_utils
from utils.settings import parse_args_inference


class IdentityModel(torch.nn.Module):
    def forward(self, x):
        return x[:, None]


class ChunkPositionModel(torch.nn.Module):
    def forward(self, x):
        # Predictions near chunk edges can differ from those at the center.
        position = torch.linspace(0, 1, x.shape[-1], device=x.device)
        return (x + position)[:, None]


class TestDemixWindows(unittest.TestCase):
    def config(self, batch_size, overlap=2):
        return ConfigDict({
            'audio': {'chunk_size': 100},
            'inference': {'num_overlap': overlap, 'batch_size': batch_size},
            'training': {'instruments': ['vocals'], 'use_amp': False},
        })

    def demix(self, mix, model, batch_size, overlap=2):
        return model_utils.demix(
            self.config(batch_size, overlap), model, mix, 'cpu', 'mdx23c'
        )['vocals']

    def test_short_clips_preserve_identity(self):
        # Include one sample, a clip shorter than one chunk, a full chunk,
        # and clips just below and above the reflect-padding threshold.
        for length, overlap, batch_size in (
            (1, 2, 8), (80, 2, 2), (100, 2, 2),
            (100, 4, 8), (150, 4, 8), (151, 4, 8),
        ):
            with self.subTest(length=length, overlap=overlap, batch=batch_size):
                mix = np.ones((2, length), dtype=np.float32)
                result = self.demix(mix, IdentityModel(), batch_size, overlap)
                np.testing.assert_allclose(result, mix, rtol=1e-6)

    def test_htdemucs_with_one_instrument_returns_dict(self):
        # inference.py and valid.py look the result up by instrument name.
        config = ConfigDict({
            'training': {'instruments': ['vocals'], 'samplerate': 100, 'segment': 1, 'use_amp': False},
            'inference': {'num_overlap': 2, 'batch_size': 2},
        })
        mix = np.ones((2, 250), dtype=np.float32)
        result = model_utils.demix(config, IdentityModel(), mix, 'cpu', 'htdemucs')
        self.assertEqual(list(result), ['vocals'])
        np.testing.assert_allclose(result['vocals'], mix, rtol=1e-6)

    def test_predictions_do_not_depend_on_batch_size(self):
        for length, overlap, batch_size, pad_batch in (
            (500, 2, 3, False), (513, 2, 8, False), (425, 4, 8, True),
        ):
            with self.subTest(length=length, overlap=overlap, batch=batch_size,
                              pad_batch=pad_batch):
                mix = np.ones((2, length), dtype=np.float32)
                model = ChunkPositionModel()
                # Exercise the batch padding used by compiled models,
                # without compiling or downloading a model.
                model.compiled_submodules = pad_batch
                expected = self.demix(mix, model, 1, overlap)
                result = self.demix(mix, model, batch_size, overlap)
                np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_single_chunk_disables_both_endpoint_fades(self):
        mix = np.ones((2, 100), dtype=np.float32)
        for batch_size in (1, 8):
            with self.subTest(batch=batch_size):
                result = self.demix(mix, IdentityModel(), batch_size, overlap=1)
                np.testing.assert_allclose(result, mix, rtol=1e-6)

    def test_chunk_boundaries_are_kept_without_overlap(self):
        for length, batch_size in ((200, 1), (250, 2), (500, 8), (513, 3)):
            with self.subTest(length=length, batch=batch_size):
                mix = np.ones((2, length), dtype=np.float32)
                result = self.demix(mix, IdentityModel(), batch_size, overlap=1)
                np.testing.assert_allclose(result, mix, rtol=1e-6)

    def test_overlap_does_not_have_to_be_a_whole_number(self):
        for length in (1, 95, 100, 101, 191, 250, 513):
            for overlap in (1.01, 1.1, 1.25, 1.5, 2.5):
                for batch_size in (1, 3):
                    with self.subTest(length=length, overlap=overlap, batch=batch_size):
                        mix = np.random.default_rng(0).uniform(0.5, 1, (2, length)).astype(np.float32)
                        result = self.demix(mix, IdentityModel(), batch_size, overlap)
                        np.testing.assert_allclose(result, mix, rtol=1e-6)

    def test_number_of_processed_chunks(self):
        # about length / chunk_size * overlap, plus the reflected borders
        for overlap, expected in ((1, 10), (1.1, 12), (1.25, 13), (2, 22), (4, 46)):
            chunks = []

            def count(x):
                chunks.append(len(x))
                return x[:, None]

            with self.subTest(overlap=overlap):
                self.demix(np.ones((2, 1000), dtype=np.float32), count, 1, overlap)
                self.assertEqual(sum(chunks), expected)

    def test_same_result_with_a_whole_number_written_as_a_float(self):
        mix = np.random.default_rng(0).normal(0, 1, (2, 513)).astype(np.float32)
        for overlap in (1, 2, 3, 7):
            result = self.demix(mix, ChunkPositionModel(), 1, float(overlap))
            np.testing.assert_array_equal(result, self.demix(mix, ChunkPositionModel(), 1, overlap))

    def test_without_extended_edges(self):
        # the chunks of the official Stem Fission dereverb code: the last one ends with the track
        for length, overlap, expected in (
            (30, 4, [0]), (100, 4, [0]), (101, 4, [0, 1]), (200, 4, [0, 25, 50, 75, 100]),
            (210, 2, [0, 50, 100, 110]), (250, 1, [0, 100, 150]),
        ):
            for batch_size in (1, 3):
                with self.subTest(length=length, overlap=overlap, batch=batch_size):
                    config = self.config(batch_size, overlap)
                    config.inference.extend_edges = False
                    mix = np.tile(np.arange(1, length + 1, dtype=np.float32), (2, 1))
                    chunks = []

                    def model(x):
                        chunks.extend(x)
                        return x[:, None]

                    result = model_utils.demix(config, model, mix, 'cpu', 'stem_fission')['vocals']
                    np.testing.assert_allclose(result, mix, rtol=1e-6)
                    self.assertEqual([int(chunk[0, 0]) - 1 for chunk in chunks], expected)
                    # a track shorter than a chunk is padded with zeros, longer ones are never padded
                    self.assertEqual(int((torch.stack(chunks) == 0).sum()), 2 * max(0, 100 - length))

    def test_extended_edges_are_the_default(self):
        mix = np.random.default_rng(0).normal(0, 1, (2, 513)).astype(np.float32)
        config = self.config(2, 4)
        config.inference.extend_edges = True
        result = model_utils.demix(config, ChunkPositionModel(), mix, 'cpu', 'mdx23c')['vocals']
        np.testing.assert_array_equal(result, self.demix(mix, ChunkPositionModel(), 2, 4))

    def test_overlap_below_one_is_rejected(self):
        for overlap in (0, 0.9):
            with self.assertRaisesRegex(ValueError, 'below 1'):
                self.demix(np.ones((2, 500), dtype=np.float32), IdentityModel(), 1, overlap)

    def test_base_window_is_not_modified(self):
        window = model_utils._getWindowingArray(100, 10)
        expected = window.clone()
        with patch.object(model_utils, '_getWindowingArray', return_value=window):
            self.demix(np.ones((2, 500), dtype=np.float32), ChunkPositionModel(), 3)
        torch.testing.assert_close(window, expected)

    def test_shift_and_tta_wrappers_preserve_short_clip(self):
        mix = np.linspace(0.1, 1, 200, dtype=np.float32).reshape(2, 100)
        config = self.config(batch_size=8, overlap=4)
        model = IdentityModel()
        result = model_utils.bigshifts_wrapper(
            config, model, mix, 'cpu', 'mdx23c', bigshifts=3
        )
        result = model_utils.apply_tta(
            config, model, mix, result, 'cpu', 'mdx23c', bigshifts=3
        )
        np.testing.assert_allclose(result['vocals'], mix, rtol=1e-6)


class TestChunkSettings(unittest.TestCase):
    def used_config(self, **options):
        """ returns the settings that inference.py separates with """
        config = ConfigDict({
            'audio': {'chunk_size': 100},
            'inference': {'num_overlap': 2, 'chunk_size': 200, 'batch_size': 1},
            'training': {'instruments': ['vocals']},
        })
        with patch.object(inference, 'get_model_from_config', return_value=(IdentityModel(), config)), \
                patch.object(inference, 'run_folder') as run_folder:
            inference.proc_folder({'model_type': 'mdx23c', 'config_path': 'unused.yaml', 'force_cpu': True, **options})
        return run_folder.call_args[0][2].inference.to_dict()

    def test_settings_of_the_config_are_the_default(self):
        self.assertEqual(self.used_config(), {'num_overlap': 2, 'chunk_size': 200, 'batch_size': 1})

    def test_options_replace_the_settings_of_the_config(self):
        self.assertEqual(self.used_config(num_overlap=1.1), {'num_overlap': 1.1, 'chunk_size': 200, 'batch_size': 1})
        self.assertEqual(self.used_config(chunk_size=300), {'num_overlap': 2, 'chunk_size': 300, 'batch_size': 1})

    def test_command_line(self):
        with patch.object(sys, 'argv', ['inference.py', '--num_overlap', '1.1', '--chunk_size', '441000']):
            args = parse_args_inference(None)
        self.assertEqual((args.num_overlap, args.chunk_size), (1.1, 441000))


if __name__ == '__main__':
    unittest.main()
