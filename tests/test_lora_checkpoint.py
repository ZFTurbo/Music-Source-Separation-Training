import argparse

import numpy as np
import pytest
import torch

from utils.model_utils import bind_lora_to_model, get_lora, load_lora_weights, load_start_checkpoint

lora = pytest.importorskip('loralib')

CONFIG = {'lora': {'r': 4, 'lora_alpha': 8, 'lora_dropout': 0.0, 'merge_weights': False, 'fan_in_fan_out': False}}


def _model(extra_layers=0):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)]
    for _ in range(extra_layers):
        layers += [torch.nn.ReLU(), torch.nn.Linear(2, 2)]
    return torch.nn.Sequential(*layers)


def _trained(model):
    trained = bind_lora_to_model(CONFIG, model)
    with torch.no_grad():
        for name, param in trained.named_parameters():
            if 'lora_B' in name:
                param.normal_()
    return trained


def _save_lora(trained, path, **extra):
    # Same layout as save_weights after a DataParallel loralib run
    torch.save({'model_state_dict': lora.lora_state_dict(torch.nn.DataParallel(trained)), **extra}, path)


def _train_args(**kwargs):
    args = dict(train_lora_loralib=False, lora_checkpoint_loralib='', train_lora_peft=False, lora_checkpoint_peft='')
    return argparse.Namespace(**{**args, **kwargs})


def test_loralib_checkpoint_is_applied_at_inference(tmp_path):
    base_path = tmp_path / 'base.ckpt'
    torch.save(_model().state_dict(), base_path)

    trained = _trained(_model())
    lora_path = tmp_path / 'lora.ckpt'
    _save_lora(trained, lora_path)

    # any model_type other than htdemucs/apollo takes the plain state-dict path
    args = argparse.Namespace(
        start_check_point=str(base_path), model_type='bs_roformer', lora_checkpoint_loralib=str(lora_path)
    )
    model = _model()
    load_start_checkpoint(args, model, torch.load(base_path), type_='inference', config=CONFIG)

    x = torch.randn(3, 4)
    torch.testing.assert_close(model(x), trained(x))
    assert not torch.allclose(model(x), _model()(x))


def test_loralib_checkpoint_is_applied_on_resume(tmp_path):
    trained = _trained(_model())
    lora_path = tmp_path / 'lora.ckpt'
    _save_lora(trained, lora_path)

    model = get_lora(_train_args(train_lora_loralib=True, lora_checkpoint_loralib=str(lora_path)), CONFIG, _model())

    x = torch.randn(3, 4)
    torch.testing.assert_close(model(x), trained(x))
    assert all(('lora_' in name) == param.requires_grad for name, param in model.named_parameters())


def test_checkpoint_with_numpy_values_loads(tmp_path):
    trained = _trained(_model())
    path = tmp_path / 'lora.ckpt'
    _save_lora(trained, path, best_metric=np.float64(0.5))

    model = bind_lora_to_model(CONFIG, _model())
    load_lora_weights(model, str(path))

    x = torch.randn(3, 4)
    torch.testing.assert_close(model(x), trained(x))


def test_loralib_checkpoint_without_lora_training_warns(tmp_path, capsys):
    model = _model()
    args = _train_args(lora_checkpoint_loralib=str(tmp_path / 'lora.ckpt'), lora_checkpoint_peft=str(tmp_path / 'peft'))
    out = get_lora(args, CONFIG, model)

    assert out is model
    printed = capsys.readouterr().out
    assert '--lora_checkpoint_loralib only works together with --train_lora_loralib' in printed
    assert '--lora_checkpoint_peft only works together with --train_lora_peft' in printed


def test_file_without_lora_weights_is_rejected(tmp_path):
    path = tmp_path / 'base.ckpt'
    torch.save(_model().state_dict(), path)

    with pytest.raises(RuntimeError, match='No LoRA weights found'):
        load_lora_weights(bind_lora_to_model(CONFIG, _model()), str(path))


def test_lora_weights_without_a_matching_layer_are_rejected(tmp_path):
    path = tmp_path / 'lora.ckpt'
    _save_lora(_trained(_model(extra_layers=1)), path)

    with pytest.raises(RuntimeError, match='2 weights .* have no matching layer'):
        load_lora_weights(bind_lora_to_model(CONFIG, _model()), str(path))


def test_lora_layers_missing_from_the_checkpoint_are_rejected(tmp_path):
    path = tmp_path / 'lora.ckpt'
    _save_lora(_trained(_model()), path)

    with pytest.raises(RuntimeError, match='2 LoRA weights of the model are not in'):
        load_lora_weights(bind_lora_to_model(CONFIG, _model(extra_layers=1)), str(path))


def test_inference_lora_load_needs_the_config(tmp_path):
    base_path = tmp_path / 'base.ckpt'
    torch.save(_model().state_dict(), base_path)
    args = argparse.Namespace(
        start_check_point=str(base_path), model_type='bs_roformer', lora_checkpoint_loralib=str(tmp_path / 'lora.ckpt')
    )

    with pytest.raises(ValueError, match='needs the model config'):
        load_start_checkpoint(args, _model(), torch.load(base_path), type_='inference')
