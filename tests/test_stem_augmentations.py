import numpy as np
import pytest
from ml_collections import ConfigDict
from omegaconf import OmegaConf

from utils.dataset import MSSDataset


@pytest.mark.parametrize('make_config', [ConfigDict, OmegaConf.create])
def test_stem_augmentations_stay_on_their_stem(make_config):
    dataset = MSSDataset.__new__(MSSDataset)
    dataset.config = make_config({'augmentations': {
        'all': {'random_polarity': 0.0, 'channel_shuffle': 0.0},
        'vocals': {'random_polarity': 1.0},
    }})
    source = np.ones((2, 8), dtype=np.float32)

    for instr, sign in (('drums', 1), ('vocals', -1), ('drums', 1)):
        np.testing.assert_array_equal(dataset.augm_data(source.copy(), instr), sign * source)
    assert dict(dataset.config['augmentations']['all']) == {'random_polarity': 0.0, 'channel_shuffle': 0.0}
