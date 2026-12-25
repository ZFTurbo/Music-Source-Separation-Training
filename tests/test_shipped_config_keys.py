"""Shipped configs holding keys the model classes do not take must still build."""
from pathlib import Path

import pytest
import yaml

from utils.settings import get_model_from_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "model_type, name",
    [
        ("bs_roformer", "config_musdb18_bs_roformer_384_8_2_485100_sage.yaml"),
        ("bs_roformer", "sage/config_musdb18_bs_roformer_384_8_2_485100_sage.yaml"),
        ("mel_band_roformer", "config_musdb18_mel_band_roformer_sage.yaml"),
        ("mel_band_roformer", "sage/config_musdb18_mel_band_roformer_sage.yaml"),
        ("bs_conformer", "config_vocals_bs_conformer.yaml"),
        ("mel_band_conformer", "config_vocals_mel_band_conformer.yaml"),
        ("mel_band_conformer", "config_musdb18_mel_band_conformer.yaml"),
        ("mel_band_conformer", "config_musdb18_mel_band_conformer_all_stems.yaml"),
    ],
)
def test_shipped_config_builds(model_type, name, tmp_path):
    config = yaml.load((ROOT / "configs" / name).read_text(), Loader=yaml.FullLoader)
    config["model"].update(dim=32, depth=1)  # full size is too heavy for a test
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(config))

    get_model_from_config(model_type, str(path))
