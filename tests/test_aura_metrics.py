import numpy as np
import pytest

from utils.metrics import get_metrics


@pytest.mark.parametrize('metric', ['aura_stft', 'aura_mrstft'])
@pytest.mark.parametrize('gain', [0.5, 2.0])
def test_aura_metrics_normalize_by_the_reference(metric, gain):
    pytest.importorskip('auraloss')
    reference = (np.random.default_rng(0).standard_normal((2, 44100)) * 0.1).astype('float32')

    value = get_metrics([metric], reference, gain * reference, reference)[metric]

    # For a pure gain error, spectral convergence ||S - gS|| / ||S|| is |1 - g|
    # and the log magnitude distance is |ln g|.
    loss = abs(1 - gain) + abs(np.log(gain))
    assert value == pytest.approx(100 / (1 + 10 * loss), rel=1e-3)
