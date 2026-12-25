import pytest
import torch
from ml_collections import ConfigDict

import train
import utils.dataset
import utils.model_utils


class Scale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (x * self.w).unsqueeze(1)


def run_training(tmp_path, monkeypatch, model, ema_momentum, num_epochs, valid, on_step=lambda: None, **kwargs):
    """Run train.py on CPU with 5 batches per epoch. `on_step` is called after each optimizer step."""
    config = ConfigDict({'training': {
        'instruments': ['vocals'], 'batch_size': 1, 'num_epochs': num_epochs, 'lr': 0.1,
        'optimizer': 'adam', 'patience': 2, 'reduce_factor': 0.9, 'q': 0.95,
        'coarse_loss_clip': False, 'grad_clip': 0, 'use_amp': False,
        'ema_momentum': ema_momentum}})

    class Loader:
        def __iter__(self):
            for step in range(5):
                if step:
                    on_step()
                yield torch.ones(1, 1, 2, 16), torch.ones(1, 2, 16)
            on_step()

        def __len__(self):
            return 5

    monkeypatch.setattr(train, 'initialize_environment', lambda *args: None)
    monkeypatch.setattr(train, 'get_model_from_config', lambda *args: (model, config))
    monkeypatch.setattr(train, 'initialize_model_and_device', lambda m, ids: ('cpu', m))
    monkeypatch.setattr(utils.dataset, 'prepare_data', lambda *args: Loader())
    monkeypatch.setattr(train, 'wandb_init', lambda *args: None)
    monkeypatch.setattr(train.wandb, 'log', lambda *args, **kwargs: None)
    monkeypatch.setattr(train, 'valid', valid)

    train.train_model({'model_type': 'mdx23c', 'config_path': 'x', 'results_path': str(tmp_path),
                       'loss': ['mse_loss'], 'data_path': ['x'], 'valid_path': ['x'], **kwargs})


@pytest.mark.parametrize('ema_momentum', [0.999, 0.0])
def test_ema_weights_are_validated_and_saved(tmp_path, monkeypatch, ema_momentum):
    model = Scale()
    raw = []
    validated = []

    def fake_valid(valid_model, *args, **kwargs):
        validated.append(next(valid_model.parameters()).item())
        return {'sdr': 1.0}, {'sdr': {'vocals': [1.0]}}

    run_training(tmp_path, monkeypatch, model, ema_momentum, 1, fake_valid,
                 on_step=lambda: raw.append(model.w.item()))

    expected = raw[0]
    for value in raw[1:]:
        expected = ema_momentum * expected + (1 - ema_momentum) * value

    best = torch.load(tmp_path / 'model_mdx23c_ep_0_sdr_1.0000.ckpt', weights_only=False)
    last = torch.load(tmp_path / 'last_mdx23c.ckpt', weights_only=False)
    Scale().load_state_dict(best['model_state_dict'], strict=True)
    assert validated == [pytest.approx(expected)]
    assert best['model_state_dict']['w'].item() == pytest.approx(expected)
    assert last['model_state_dict']['w'].item() == pytest.approx(raw[-1])


def test_validated_ema_model_is_compiled(tmp_path, monkeypatch):
    compiled = []
    validated = []

    def fake_valid(valid_model, *args, **kwargs):
        validated.append(valid_model.module)
        return {'sdr': 1.0}, {'sdr': {'vocals': [1.0]}}

    monkeypatch.setattr(utils.model_utils, 'compile_model', lambda module, inplace: compiled.append(module))
    run_training(tmp_path, monkeypatch, Scale(), 0.999, 1, fake_valid, compile=True)

    assert validated[0] in compiled


def test_ema_does_not_average_into_merged_lora_weights(tmp_path, monkeypatch):
    lora = pytest.importorskip('loralib')

    class LoraModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # merge_weights=True is the loralib default
            self.linear = lora.Linear(16, 16, r=1, bias=False)
            self.linear.weight.requires_grad = False

        def forward(self, x):
            return self.linear(x).unsqueeze(1)

    model = LoraModel()
    frozen = model.linear.weight.detach().clone()
    base_weights = []

    def fake_valid(valid_model, *args, **kwargs):
        layer = valid_model.eval().module.linear
        base_weights.append(layer.weight - layer.lora_B @ layer.lora_A * layer.scaling)
        return {'sdr': 1.0}, {'sdr': {'vocals': [1.0]}}

    run_training(tmp_path, monkeypatch, model, 0.5, 2, fake_valid)

    assert len(base_weights) == 2
    for weight in base_weights:
        torch.testing.assert_close(weight, frozen)
