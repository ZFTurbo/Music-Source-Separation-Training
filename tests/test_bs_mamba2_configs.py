import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from torch import nn

from utils.settings import get_model_from_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class Stub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


STUBS = {
    "mamba_ssm": {},
    "mamba_ssm.modules": {},
    "mamba_ssm.modules.mamba_simple": {"Mamba": Stub},
    "mamba_ssm.modules.mamba2": {"Mamba2": Stub},
    "mamba_ssm.modules.block": {"Block": Stub},
    "mamba_ssm.modules.mlp": {"GatedMLP": Stub},
    "mamba_ssm.models": {},
    "mamba_ssm.models.mixer_seq_simple": {"_init_weights": Stub},
    "mamba_ssm.ops": {},
    "mamba_ssm.ops.triton": {},
    "mamba_ssm.ops.triton.layer_norm": {"RMSNorm": Stub},
}


@pytest.fixture(autouse=True)
def stub_optional_packages(monkeypatch):
    for name, attributes in STUBS.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    name = "models.bs_mamba2_code.bs_mamba2"
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]


@pytest.mark.parametrize("name", [
    "config_vocals_bs_mamba2.yaml",
    "config_musdb18_bs_mamba2.yaml",
])
def test_shipped_config_builds_model(tmp_path, name):
    with open(CONFIGS / name) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config["model"]["depth"] = 1
    config["model"]["dim"] = 32
    path = tmp_path / name
    with open(path, "w") as f:
        yaml.dump(config, f)

    get_model_from_config("bs_mamba2", str(path))
