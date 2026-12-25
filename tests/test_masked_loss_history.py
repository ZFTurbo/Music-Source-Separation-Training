import argparse

import pytest
import torch
from ml_collections import ConfigDict

from utils.losses import choice_loss, masked_loss


def build(q_history=None, coarse=True):
    training = {'q': 0.95, 'coarse_loss_clip': coarse}
    if q_history is not None:
        training['q_history'] = q_history
    args = argparse.Namespace(loss=['masked_loss'], masked_loss_coef=1.0)
    return choice_loss(args, ConfigDict({'training': training}))


def random_batch(rng, batch, stems=4, length=64):
    scale = torch.rand(batch, stems, 1, 1, generator=rng) + 0.1
    return (torch.randn(batch, stems, 2, length, generator=rng) * scale,
            torch.zeros(batch, stems, 2, length))


@pytest.mark.parametrize('coarse', [True, False])
@pytest.mark.parametrize('q_history', [None, 1])
def test_history_of_one_batch_keeps_the_original_loss(coarse, q_history):
    rng = torch.Generator().manual_seed(0)
    loss_fn = build(q_history, coarse)
    for batch in (1, 2, 5, 2):
        y_, y = random_batch(rng, batch)
        assert torch.equal(loss_fn(y_, y), masked_loss(y_, y, q=0.95, coarse=coarse))


@pytest.mark.parametrize('q_history', [None, 100])
def test_batch_of_one_is_not_masked(q_history):
    rng = torch.Generator().manual_seed(0)
    y_, y = random_batch(rng, 1)
    y_.requires_grad_()
    loss = build(q_history)(y_, y)
    loss.backward()
    assert torch.isclose(loss, torch.nn.functional.mse_loss(y_, y))
    assert (y_.grad.abs().sum(dim=(-1, -2)) > 0).all()


@pytest.mark.parametrize('q_history, low, high', [(1, 0.5, 0.5), (100, 0.03, 0.07)])
def test_history_drops_the_requested_share_of_a_small_batch(q_history, low, high):
    rng = torch.Generator().manual_seed(0)
    loss_fn = build(q_history)
    dropped = total = 0
    for step in range(700):
        y_, y = random_batch(rng, 2)
        y_.requires_grad_()
        loss_fn(y_, y).backward()
        if step >= 100:
            zero = y_.grad.abs().sum(dim=(-1, -2)) == 0
            dropped += zero.sum().item()
            total += zero.numel()
    assert low <= dropped / total <= high


def test_fully_masked_batch_gives_zero_loss_and_gradient():
    rng = torch.Generator().manual_seed(0)
    loss_fn = build(100)
    for _ in range(100):
        loss_fn(*random_batch(rng, 2))
    y_, y = random_batch(rng, 2)
    y_ = (y_ * 1000).requires_grad_()
    loss = loss_fn(y_, y)
    loss.backward()
    assert loss.item() == 0
    assert torch.equal(y_.grad, torch.zeros_like(y_))


def test_nan_batch_and_other_stem_count_do_not_break_the_next_batches():
    rng = torch.Generator().manual_seed(0)
    loss_fn = build(100)
    for _ in range(10):
        loss_fn(*random_batch(rng, 2))
    y_, y = random_batch(rng, 2)
    y_[0, 0, 0, 0] = float('nan')
    loss_fn(y_, y)
    assert loss_fn(*random_batch(rng, 2)) > 0
    assert loss_fn(*random_batch(rng, 2, stems=3)) > 0


@pytest.mark.parametrize('q_history, coarse', [(0, True), (5, False)])
def test_invalid_history_settings_are_rejected(q_history, coarse):
    with pytest.raises(ValueError, match='q_history'):
        build(q_history, coarse)
