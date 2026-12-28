import unittest

import numpy as np

from ensemble import average_waveforms


class TestEnsembleFft(unittest.TestCase):
    def test_fft_types_keep_input_precision(self):
        noise = np.random.default_rng(0).uniform(-0.5, 0.5, (2, 8192))
        for dtype in (np.float32, np.float64):
            wave = noise.astype(dtype)
            for algorithm in ('avg_fft', 'median_fft', 'min_fft', 'max_fft'):
                with self.subTest(algorithm=algorithm, dtype=dtype.__name__):
                    result = average_waveforms([wave, wave], [2.0, 1.0], algorithm)
                    self.assertEqual(result.dtype, dtype)
                    np.testing.assert_allclose(result, wave, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
