from unittest.mock import patch

import pytest
import torch

from models.bs_roformer import BSRoformer


def small_model(**kwargs):
    return BSRoformer(dim=16, depth=1, heads=2, dim_head=8, num_stems=3,
                      freqs_per_bands=(4, 4, 8, 17), stft_n_fft=64,
                      stft_win_length=64, stft_hop_length=16,
                      multi_stft_resolutions_window_sizes=(64,), multi_stft_hop_size=16,
                      **kwargs)


@pytest.mark.parametrize('stereo', [False, True])
@pytest.mark.parametrize('zero_dc', [False, True])
@torch.inference_mode()
def test_repeated_decodes_share_the_transformer_and_preserve_the_input(stereo, zero_dc):
    torch.manual_seed(27)
    model = small_model(stereo=stereo, zero_dc=zero_dc).eval()
    audio = torch.randn(2, 2, 513) if stereo else torch.randn(2, 513)
    expected = model(audio)
    assert expected.shape == (2, 3, 2 if stereo else 1, 513)
    transformer = model.layers[0][0]
    with patch.object(transformer, 'forward', wraps=transformer.forward) as shared:
        encoded = model.encode(audio)
        spectrum = encoded.spectrum.clone()
        for ids in ([2], [1, 0], [2], None):
            actual = model.decode(encoded, active_stem_ids=ids)
            torch.testing.assert_close(actual, expected if ids is None else expected[:, ids])
        shared.assert_called_once()
        assert torch.equal(encoded.spectrum, spectrum)


@torch.inference_mode()
def test_interleaved_chunks_keep_their_own_spectrum_and_length():
    model = small_model().eval()
    a, b = torch.randn(1, 507), torch.randn(1, 509)
    first = model.encode(a)
    second = model.encode(b)
    torch.testing.assert_close(model.decode(first, [0]), model(a, active_stem_ids=[0]))
    torch.testing.assert_close(model.decode(second, [1]), model(b, active_stem_ids=[1]))


def test_training_loss_uses_selected_targets_and_backpropagates():
    model = small_model(use_torch_checkpoint=True).train()
    audio = torch.randn(1, 512)
    target = torch.randn(1, 3, 1, 512)
    ids = [2, 0]
    loss, (waveform, spectral) = model(audio, target, ids, return_loss_breakdown=True)
    with torch.no_grad():
        predicted = model(audio, active_stem_ids=ids)
        torch.testing.assert_close(waveform, (predicted - target[:, ids]).abs().mean())
        torch.testing.assert_close(loss, waveform + model.multi_stft_resolution_loss_weight * spectral)
    loss.backward()
    assert model.final_norm.gamma.grad is not None
    assert next(model.mask_estimators[2].parameters()).grad is not None
    assert next(model.mask_estimators[1].parameters()).grad is None
