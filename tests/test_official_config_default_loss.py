"""The official RoFormer configs must train with the default loss (no `--loss`)."""
from pathlib import Path

import pytest
import torch

from utils.losses import choice_loss
from utils.settings import load_config, parse_args_train, resolve_training_loss


@pytest.mark.parametrize('dataset', ['musdb18', 'vocals'])
@pytest.mark.parametrize('model_type', ['bs_roformer_official', 'mel_roformer_official', 'vit_mel_roformer'])
def test_default_loss_of_official_config(model_type, dataset):
    path = Path(__file__).resolve().parents[1] / 'configs' / f'config_{dataset}_{model_type}.yaml'
    config = load_config(model_type, path)
    args = resolve_training_loss(parse_args_train({'model_type': model_type}))
    stems = 1 if config.training.target_instrument else len(config.training.instruments)
    rng = torch.Generator().manual_seed(0)
    y_ = torch.randn(config.training.batch_size, stems, 2, 64, generator=rng).requires_grad_()
    y = torch.zeros_like(y_)

    loss = choice_loss(args, config)(y_, y)
    loss.backward()

    assert args.loss == ['masked_loss']
    assert loss > 0
    assert (y_.grad.abs().sum(dim=(-1, -2)) > 0).all()
