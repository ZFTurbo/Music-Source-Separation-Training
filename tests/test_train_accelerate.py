from pathlib import Path
import zipfile

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn
from ml_collections import ConfigDict


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(4)
        self.drop = nn.Dropout(p=0.5)
        self.out = nn.Conv1d(4, 2, kernel_size=1)

    def forward(self, x):
        h = self.drop(self.bn(self.conv(x)))
        return self.out(h).unsqueeze(1)


@pytest.fixture
def accelerate_train():
    pytest.importorskip("accelerate")
    from accelerate.state import AcceleratorState
    import train_accelerate

    return train_accelerate, AcceleratorState


def make_config(num_epochs=1, patience=2, ema_momentum=0.0):
    return ConfigDict({
        "audio": {"chunk_size": 64, "num_channels": 2, "sample_rate": 8000, "min_mean_abs": 0.0},
        "training": {
            "instruments": ["vocals"],
            "target_instrument": "vocals",
            "other_fix": False,
            "batch_size": 1,
            "num_epochs": num_epochs,
            "num_steps": 1,
            "lr": 1e-3,
            "optimizer": "adam",
            "patience": patience,
            "reduce_factor": 0.5,
            "q": 0.95,
            "coarse_loss_clip": False,
            "grad_clip": 0,
            "use_amp": False,
            "ema_momentum": ema_momentum,
            "read_metadata_procs": 1,
        },
        "inference": {"batch_size": 1, "num_overlap": 2},
        "augmentations": {"enable": False},
    })


def make_dataset(root: Path):
    rng = np.random.default_rng(7)
    vocals = rng.normal(0.0, 0.2, (128, 2)).astype(np.float32)
    for split in ("train", "valid"):
        song = root / split / "song0"
        song.mkdir(parents=True, exist_ok=True)
        sf.write(song / "vocals.wav", vocals, 8000, subtype="FLOAT")
        sf.write(song / "mixture.wav", vocals, 8000, subtype="FLOAT")
    return root / "train", root / "valid"


def save_with_cuda_tag(payload, dest: Path):
    raw = dest.with_suffix(".tmp")
    torch.save(payload, raw)
    with zipfile.ZipFile(raw, "r") as zin, zipfile.ZipFile(dest, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("data.pkl"):
                data = data.replace(b"X\x03\x00\x00\x00cpu", b"X\x07\x00\x00\x00cuda:99")
            zout.writestr(info, data)
    raw.unlink()


def run_inprocess(
    tmp_path, monkeypatch, accelerate_train, model, config, extra_args=()
):
    train_accelerate, state_cls = accelerate_train
    train_dir, valid_dir = make_dataset(tmp_path)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(torch.multiprocessing, "set_start_method", lambda *a, **k: None)
    monkeypatch.setattr(train_accelerate, "get_model_from_config", lambda *a, **k: (model, config))
    monkeypatch.setattr(train_accelerate.wandb, "init", lambda *a, **k: None)
    monkeypatch.setattr(train_accelerate.wandb, "log", lambda *a, **k: None)
    argv = [
        "--model_type", "mdx23c",
        "--config_path", "unused",
        "--data_path", str(train_dir),
        "--valid_path", str(valid_dir),
        "--results_path", str(tmp_path / "results"),
        "--use_mse_loss",
        *extra_args,
    ]
    state_cls._reset_state(True)
    try:
        train_accelerate.train_model(argv)
    finally:
        state_cls._reset_state(True)


@pytest.mark.parametrize("ckpt_format", ["raw", "train_ckpt"])
def test_start_checkpoint_loads_raw_and_train_formats(
    tmp_path, monkeypatch, accelerate_train, ckpt_format
):
    source = TinyNet()
    with torch.no_grad():
        for idx, param in enumerate(source.parameters()):
            param.fill_(0.1 * (idx + 1))
        source.bn.running_mean.fill_(0.25)
        source.bn.running_var.fill_(2.5)
        source.bn.num_batches_tracked.fill_(7)

    ckpt_path = tmp_path / f"{ckpt_format}.ckpt"
    if ckpt_format == "raw":
        payload = source.state_dict()
    else:
        payload = {
            "epoch": 4,
            "best_metric": np.float32(1.5),
            "model_state_dict": source.state_dict(),
        }
    save_with_cuda_tag(payload, ckpt_path)

    target = TinyNet()
    with torch.no_grad():
        for param in target.parameters():
            param.fill_(-0.75)

    run_inprocess(
        tmp_path,
        monkeypatch,
        accelerate_train,
        target,
        make_config(num_epochs=0),
        extra_args=("--start_check_point", str(ckpt_path)),
    )

    for key, expected in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], expected)
