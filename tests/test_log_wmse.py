from types import SimpleNamespace

import pytest
import torch

from utils.losses import choice_loss
from utils.metrics import get_metrics


def stereo_audio():
    rng = torch.Generator().manual_seed(41)
    return torch.randn(2, 32768, generator=rng) * torch.tensor([[0.1], [0.01]])


def test_validation_log_wmse_preserves_channel_scaling():
    mix = stereo_audio()
    # Identical waveforms at different levels should receive equal weight.
    mix[1] = mix[0] * 0.1
    reference = mix * 0.4
    # Halving the estimate in either channel gives the same relative error.
    left = reference.clone()
    left[0] *= 0.5
    right = reference.clone()
    right[1] *= 0.5

    def score(estimate):
        return get_metrics(['log_wmse'], reference.numpy(), estimate.numpy(),
                           mix.numpy())['log_wmse']

    assert score(left) == pytest.approx(score(right), abs=1e-3)
    assert score(reference) > score(left)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('stems', [1, 4])
def test_training_log_wmse_backpropagates(stems, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    mix = stereo_audio().unsqueeze(0).to(device)
    target = mix / stems
    if stems > 1:
        target = target.unsqueeze(1).repeat(1, stems, 1, 1)
    estimate = (0.8 * target).requires_grad_()
    args = SimpleNamespace(loss=['log_wmse_loss'], log_wmse_loss_coef=1.0)
    config = SimpleNamespace(audio=SimpleNamespace(sample_rate=44100), training=SimpleNamespace())
    loss = choice_loss(args, config)
    value = loss(estimate, target, mix)
    assert value < loss(torch.zeros_like(target), target, mix)
    value.backward()
    assert torch.isfinite(estimate.grad).all()
    assert estimate.grad.abs().sum() > 0
