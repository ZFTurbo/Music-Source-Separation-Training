import unittest
from unittest.mock import Mock, patch

from ml_collections import ConfigDict

import inference


class TestInferenceDevice(unittest.TestCase):
    def device(self, cuda=False, xpu=False, mps=False, model_type='bs_roformer', **options):
        """ returns the device that inference.py chooses when these ones are available """
        config = ConfigDict({'audio': {}, 'inference': {}, 'training': {'instruments': ['vocals']}})
        model = Mock()
        with patch.object(inference.torch.cuda, 'is_available', return_value=cuda), \
                patch.object(inference.torch.xpu, 'is_available', return_value=xpu), \
                patch.object(inference.torch.backends.mps, 'is_available', return_value=mps), \
                patch.object(inference, 'get_model_from_config', return_value=(model, config)), \
                patch.object(inference, 'compile_model') as compile_model, \
                patch.object(inference, 'run_folder') as run_folder:
            inference.proc_folder({'model_type': model_type, 'config_path': 'unused.yaml', **options})
        self.compiled = compile_model.called
        device = run_folder.call_args[0][3]
        model.to.assert_called_once_with(device)
        return device

    def test_choice(self):
        self.assertEqual(self.device(), 'cpu')
        self.assertEqual(self.device(xpu=True), 'xpu')
        self.assertEqual(self.device(xpu=True, model_type='mel_band_roformer'), 'cpu')
        self.assertEqual(self.device(mps=True), 'mps')
        self.assertEqual(self.device(cuda=True, xpu=True), 'cuda:0')
        self.assertEqual(self.device(cuda=True, xpu=True, force_cpu=True), 'cpu')

    def test_compile_is_only_for_cuda(self):
        self.device(xpu=True, compile=True)
        self.assertFalse(self.compiled)
        self.device(cuda=True, compile=True)
        self.assertTrue(self.compiled)


if __name__ == '__main__':
    unittest.main()
