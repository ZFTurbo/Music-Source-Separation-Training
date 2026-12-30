import pytest
import torch
from torch.nn import functional as F

from models.bs_roformer import BSConformer, MelBandConformer

MODELS = [
    (BSConformer, {"freqs_per_bands": (512, 513)}),
    (MelBandConformer, {"num_bands": 2}),
]


@pytest.mark.parametrize("model_class, bands", MODELS)
@pytest.mark.parametrize("num_stems, active_stem_ids", [(1, None), (2, None), (2, [1])])
def test_loss_and_inference(model_class, bands, num_stems, active_stem_ids):
    torch.manual_seed(0)
    model = model_class(
        dim=8, depth=1, stereo=True, num_stems=num_stems, heads=1, dim_head=8,
        flash_attn=False, stft_n_fft=2048, attn_dropout=0.0, ff_dropout=0.0, **bands,
    )
    mix = torch.randn(2, 2, 8192)
    target = torch.randn(2, num_stems, 2, 8192)
    stems = num_stems if active_stem_ids is None else len(active_stem_ids)

    with torch.no_grad():
        output = model(mix, active_stem_ids=active_stem_ids)
    assert output.shape == ((2, 2, 8192) if stems == 1 else (2, stems, 2, 8192))

    loss, (l1, _) = model(
        mix, target, active_stem_ids=active_stem_ids, return_loss_breakdown=True
    )
    expected = target[:, active_stem_ids or list(range(num_stems))]
    torch.testing.assert_close(l1, F.l1_loss(output.reshape(expected.shape), expected))
    loss.backward()
