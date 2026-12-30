import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import yaml
from ml_collections import ConfigDict

import inference
from scripts.keep_instruments import keep_instruments, parse_args
from utils import model_utils
from utils.settings import get_model_from_config, select_instruments, select_mask_estimators

INSTRUMENTS = ['bass', 'vocals', 'drums', 'piano']
MODEL = {'dim': 16, 'depth': 1, 'stereo': True, 'num_stems': 4, 'dim_head': 8, 'heads': 2}


def make_config(model_type, **training):
    return {
        'audio': {'sample_rate': 44100, 'chunk_size': 8192, 'num_channels': 2},
        'model': {**MODEL, **({'num_bands': 8} if model_type.startswith('mel') else {})},
        'training': {'instruments': INSTRUMENTS, 'target_instrument': None, 'use_amp': False, **training},
        'inference': {'num_overlap': 2, 'batch_size': 1},
    }


class TestSelectInstruments(unittest.TestCase):
    def select(self, names, model_type='bs_roformer', **training):
        config = ConfigDict(make_config(model_type, **training))
        return select_instruments(model_type, config, names), config

    def test_keeps_the_order_of_the_model(self):
        ids, config = self.select(['piano', 'vocals'])
        self.assertEqual(ids, [1, 3])
        self.assertEqual(list(config.training.instruments), ['vocals', 'piano'])
        self.assertEqual(config.model.num_stems, 2)

    def test_instrumental_needs_the_subtracted_instrument(self):
        self.assertEqual(self.select(['instrumental'])[0], [1])
        self.assertEqual(self.select(['instrumental', 'drums'])[0], [1, 2])
        no_vocals = ['bass', 'other', 'drums', 'piano']
        self.assertEqual(self.select(['instrumental', 'drums'], instruments=no_vocals)[0], [0, 2])
        # an output of the model with this name is not subtracted
        with_instrumental = ['bass', 'vocals', 'drums', 'instrumental']
        self.assertEqual(self.select(['instrumental'], instruments=with_instrumental)[0], [3])

    def test_nothing_changes_when_nothing_can_be_left_out(self):
        for name, (ids, config) in {
            'all instruments': self.select(INSTRUMENTS),
            'unknown name': self.select(['piano', 'guitar']),
            'other type of model': self.select(['piano'], model_type='scnet'),
            'one target': self.select(['piano'], target_instrument='piano'),
            'other number of outputs': self.select(['bass'], instruments=['bass', 'vocals']),
        }.items():
            with self.subTest(name):
                self.assertEqual(ids, [])
                self.assertEqual(config.model.num_stems, 4)

    def test_select_mask_estimators(self):
        weights = {'model.layers.0.w': 'shared', 'model.mask_estimators.1.a': 1, 'model.mask_estimators.1.b.0': 2,
                   'model.mask_estimators.2.a': 3, 'model.mask_estimators.10.a': 4, 'other.mask_estimators.0.a': 5}
        select_mask_estimators(weights, [1, 10], 'model.')
        expected = {'model.layers.0.w': 'shared', 'model.mask_estimators.0.a': 1, 'model.mask_estimators.0.b.0': 2,
                    'model.mask_estimators.1.a': 4, 'other.mask_estimators.0.a': 5}
        self.assertEqual(weights, expected)
        select_mask_estimators(weights, [1, 10], 'model.')  # already done
        self.assertEqual(weights, expected)


class TestSelectedModel(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def make_model(self, model_type):
        """ writes the config and the weights of a small model, returns the model """
        self.config_path = str(self.root / 'model.yaml')
        self.checkpoint_path = str(self.root / 'model.ckpt')
        with open(self.config_path, 'w') as f:
            yaml.dump(make_config(model_type), f)
        torch.manual_seed(0)
        model, _ = get_model_from_config(model_type, self.config_path)
        torch.save(model.state_dict(), self.checkpoint_path)
        return model.eval()

    def test_same_result_as_the_complete_model(self):
        audio = torch.randn(1, 2, 8192)
        for model_type in ('bs_roformer', 'bs_conformer', 'mel_band_roformer', 'mel_band_conformer'):
            with self.subTest(model_type), torch.no_grad():
                complete = self.make_model(model_type)(audio)
                for names, ids in ((['piano'], [3]), (['drums', 'bass'], [0, 2])):
                    model, config = get_model_from_config(model_type, self.config_path, instruments=names)
                    self.assertEqual(len(model.mask_estimators), len(ids))
                    self.assertEqual(list(config.training.instruments), [INSTRUMENTS[i] for i in ids])
                    model.load_state_dict(torch.load(self.checkpoint_path))
                    result = model.eval()(audio).reshape(1, len(ids), 2, -1)
                    torch.testing.assert_close(result, complete[:, ids], rtol=0, atol=1e-6)
                    model.load_state_dict(model.state_dict())  # its own weights are already selected
                    torch.testing.assert_close(model(audio).reshape(1, len(ids), 2, -1), result, rtol=0, atol=0)

    def test_wrong_checkpoint_is_still_rejected(self):
        self.make_model('bs_roformer')
        weights = torch.load(self.checkpoint_path)
        weights = {k: v for k, v in weights.items() if not k.startswith('mask_estimators.3.to_freqs.5')}
        model, _ = get_model_from_config('bs_roformer', self.config_path, instruments=['piano'])
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            model.load_state_dict(weights)

    def separate(self, instruments, **options):
        """ runs the complete inference.py, returns the written sounds """
        folder = self.root / 'input'
        folder.mkdir(exist_ok=True)
        audio = np.random.default_rng(0).normal(0, 0.1, (20000, 2)).astype(np.float32)
        sf.write(str(folder / 'song.wav'), audio, 44100, subtype='FLOAT')
        with tempfile.TemporaryDirectory(dir=self.root) as store_dir:
            inference.proc_folder({
                'model_type': 'bs_roformer', 'config_path': self.config_path,
                'start_check_point': self.checkpoint_path, 'input_folder': str(folder), 'store_dir': store_dir,
                'force_cpu': True, 'disable_detailed_pbar': True, 'instruments': instruments, **options,
            })
            song = os.path.join(store_dir, 'song')
            return {name[:-4]: sf.read(os.path.join(song, name), dtype='float32')[0] for name in os.listdir(song)}

    def test_inference_computes_only_the_selected_instruments(self):
        self.make_model('bs_roformer')
        computed = []

        def demix(config, model, *args, **kwargs):
            computed.append(len(model.mask_estimators))
            return original(config, model, *args, **kwargs)

        original = model_utils.demix
        with patch.object(model_utils, 'demix', demix):
            for options in ({}, {'use_tta': True, 'bigshifts': 2}, {'extract_instrumental': True}):
                with self.subTest(options):
                    everything = self.separate(None, **options)
                    self.assertEqual(set(computed), {4})
                    computed.clear()
                    names = ['piano', 'instrumental'] if 'extract_instrumental' in options else ['piano']
                    selected = self.separate(names, **options)
                    self.assertEqual(set(computed), {len(names)})  # the instrumental track needs the vocals
                    computed.clear()
                    self.assertEqual(sorted(selected), sorted(names))
                    for name in names:
                        np.testing.assert_allclose(selected[name], everything[name], rtol=0, atol=1e-6)

    def test_selected_inference_maps_weights_and_supports_legacy_checkpoints(self):
        model = self.make_model('bs_roformer')
        with patch.object(torch, 'load', wraps=torch.load) as load:
            complete = self.separate(None)
            self.assertNotIn('mmap', load.call_args.kwargs)
            selected = self.separate(['piano'])
            self.assertTrue(load.call_args.kwargs['mmap'])
        np.testing.assert_allclose(selected['piano'], complete['piano'], rtol=0, atol=1e-6)

        torch.save(model.state_dict(), self.checkpoint_path, _use_new_zipfile_serialization=False)
        legacy = self.separate(['piano'])
        np.testing.assert_array_equal(legacy['piano'], selected['piano'])

    def test_checkpoint_errors_are_not_retried(self):
        with patch.object(torch, 'load', side_effect=RuntimeError('invalid archive')) as load:
            with self.assertRaisesRegex(RuntimeError, 'invalid archive'):
                inference.load_inference_checkpoint('broken.ckpt', selected_masks=True)
            load.assert_called_once()

    def test_mixture_consistency_uses_all_instruments(self):
        self.make_model('bs_roformer')
        for method in ('waveform', 'stft'):
            options = {'mix_consistency': method, 'extract_instrumental': True}
            everything = self.separate(None, **options)
            for names in (['piano'], ['drums', 'piano'], ['instrumental']):
                with self.subTest(method=method, names=names):
                    selected = self.separate(names, **options)
                    self.assertEqual(sorted(selected), sorted(names))
                    for name in names:
                        np.testing.assert_allclose(selected[name], everything[name], rtol=0, atol=1e-6)

    def test_loralib_weights_of_the_complete_model(self):
        try:
            import loralib
        except ImportError:
            self.skipTest('loralib is needed')
        self.make_model('bs_roformer')
        lora = {'r': 2, 'lora_alpha': 4, 'lora_dropout': 0.0, 'merge_weights': False, 'fan_in_fan_out': False}
        config = {**make_config('bs_roformer'), 'lora': lora}
        with open(self.config_path, 'w') as f:
            yaml.dump(config, f)
        model, config = get_model_from_config('bs_roformer', self.config_path)
        model_utils.bind_lora_to_model(config, model)
        with torch.no_grad():
            for name, weight in model.named_parameters():
                if 'lora_B' in name:
                    weight.normal_(0, 0.1)
        lora_path = str(self.root / 'lora.ckpt')
        torch.save(loralib.lora_state_dict(model), lora_path)

        everything = self.separate(None, lora_checkpoint_loralib=lora_path)
        selected = self.separate(['piano'], lora_checkpoint_loralib=lora_path)
        np.testing.assert_allclose(selected['piano'], everything['piano'], rtol=0, atol=1e-6)
        self.assertGreater(np.abs(everything['piano'] - self.separate(['piano'])['piano']).max(), 1e-4)

    def test_smaller_checkpoint(self):
        self.make_model('bs_roformer')
        everything = self.separate(None)
        complete_size = os.path.getsize(self.checkpoint_path)
        options = {'model_type': 'bs_roformer', 'config_path': self.config_path,
                   'start_check_point': self.checkpoint_path, 'output_file': str(self.root / 'small' / 'piano.ckpt')}
        # a checkpoint of a training run, in half precision
        weights = {k: v.half() if v.is_floating_point() else v for k, v in torch.load(self.checkpoint_path).items()}
        torch.save({'epoch': 1, 'model_state_dict': weights}, self.checkpoint_path)
        half = self.separate(['piano'])
        keep_instruments(parse_args({**options, 'instruments': ['piano']}))

        saved = torch.load(options['output_file'])
        self.assertEqual({v.dtype for k, v in saved.items() if 'mask_estimators' in k}, {torch.float16})
        self.assertLess(os.path.getsize(options['output_file']), complete_size / 2)
        self.config_path, self.checkpoint_path = str(self.root / 'small' / 'piano.yaml'), options['output_file']
        small = self.separate(None)
        self.assertEqual(list(small), ['piano'])
        np.testing.assert_array_equal(small['piano'], half['piano'])
        self.assertLess(np.abs(small['piano'] - everything['piano']).max(), 1e-2)

    def test_smaller_checkpoint_refuses_bad_options(self):
        self.make_model('bs_roformer')
        options = {'model_type': 'bs_roformer', 'config_path': self.config_path,
                   'start_check_point': self.checkpoint_path, 'instruments': ['piano']}
        with self.assertRaisesRegex(ValueError, 'overwritten'):
            keep_instruments(parse_args({**options, 'output_file': self.checkpoint_path}))
        for instruments in (['guitar'], INSTRUMENTS):
            with self.assertRaisesRegex(ValueError, "Can't keep only"):
                keep_instruments(parse_args({**options, 'instruments': instruments,
                                             'output_file': str(self.root / 'small.ckpt')}))


class TestBigShifts(unittest.TestCase):
    def test_same_result_as_the_mean_of_all_passes(self):
        mix = np.random.default_rng(0).normal(0, 0.1, (2, 1000)).astype(np.float32)

        def demix(config, model, mix, *args):
            position = np.linspace(0, 1, mix.shape[1], dtype=np.float32)
            return {'vocals': mix * position, 'drums': mix - position}

        for shifts in (0, 1, 3, 7):
            for source, array in ((mix, mix.copy()), (mix[::-1], mix[::-1].copy()), (torch.tensor(mix), mix.copy())):
                passes = []
                for shift in [i * (1000 // max(shifts, 1)) for i in range(max(shifts, 1))]:
                    result = demix(None, None, np.roll(array, shift, axis=1))
                    passes.append({k: np.roll(v, -shift, axis=1) for k, v in result.items()})
                with self.subTest(shifts=shifts), patch.object(model_utils, 'demix', demix):
                    result = model_utils.bigshifts_wrapper(None, None, source, 'cpu', 'mdx23c', bigshifts=shifts)
                    for name in ('vocals', 'drums'):
                        np.testing.assert_array_equal(result[name], np.mean([p[name] for p in passes], axis=0))
                        self.assertEqual(result[name].dtype, np.float32)
                np.testing.assert_array_equal(torch.tensor(array), torch.tensor(np.ascontiguousarray(source)))  # not changed


if __name__ == '__main__':
    unittest.main()
