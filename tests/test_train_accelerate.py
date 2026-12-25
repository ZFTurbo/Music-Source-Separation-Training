import json
import os
from pathlib import Path
import socket
import subprocess
import sys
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


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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


def test_multiprocess_scheduler_matches_single_process(
    tmp_path, monkeypatch, accelerate_train
):
    train_accelerate, _ = accelerate_train
    single_lrs = []
    single_opts = []
    orig_adam = train_accelerate.Adam

    class TrackAdam(orig_adam):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            single_opts.append(self)

    orig_valid = train_accelerate.valid

    def track_valid(*args, **kwargs):
        single_lrs.append(single_opts[0].param_groups[0]["lr"])
        return orig_valid(*args, **kwargs)

    monkeypatch.setattr(train_accelerate, "Adam", TrackAdam)
    monkeypatch.setattr(train_accelerate, "demix", lambda c, m, mix, *a, **k: {"vocals": 0.5 * mix})
    monkeypatch.setattr(train_accelerate, "valid", track_valid)

    run_inprocess(
        tmp_path / "single",
        monkeypatch,
        accelerate_train,
        TinyNet(),
        make_config(num_epochs=6, patience=2),
    )
    assert single_lrs == [1e-3, 1e-3, 1e-3, 1e-3, 5e-4, 5e-4]

    multi_dir = tmp_path / "multi"
    train_dir, valid_dir = make_dataset(multi_dir)
    runner = multi_dir / "run_multi.py"
    runner.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "import torch.nn as nn\n"
        "from ml_collections import ConfigDict\n"
        "import train_accelerate as T\n"
        "class Tiny(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.conv = nn.Conv1d(2, 2, 1)\n"
        "    def forward(self, x):\n"
        "        return self.conv(x).unsqueeze(1)\n"
        "cfg = ConfigDict({\n"
        "    'audio': {'chunk_size': 64, 'num_channels': 2, 'sample_rate': 8000,\n"
        "              'min_mean_abs': 0.0},\n"
        "    'training': {\n"
        "        'instruments': ['vocals'], 'target_instrument': 'vocals', 'other_fix': False,\n"
        "        'batch_size': 1, 'num_epochs': 6, 'num_steps': 1, 'lr': 1e-3,\n"
        "        'optimizer': 'adam', 'patience': 2, 'reduce_factor': 0.5, 'q': 0.95,\n"
        "        'coarse_loss_clip': False, 'grad_clip': 0, 'use_amp': False,\n"
        "        'ema_momentum': 0.0, 'read_metadata_procs': 1,\n"
        "    },\n"
        "    'inference': {'batch_size': 1, 'num_overlap': 2},\n"
        "    'augmentations': {'enable': False},\n"
        "})\n"
        "T.get_model_from_config = lambda *a, **k: (Tiny(), cfg)\n"
        "T.demix = lambda c, m, mix, *a, **k: {'vocals': 0.5 * mix}\n"
        "opts = []\n"
        "OrigAdam = T.Adam\n"
        "class SpyAdam(OrigAdam):\n"
        "    def __init__(self, *a, **k):\n"
        "        super().__init__(*a, **k)\n"
        "        opts.append(self)\n"
        "T.Adam = SpyAdam\n"
        "lrs = []\n"
        "orig_valid = T.valid\n"
        "def spy_valid(*a, **k):\n"
        "    lrs.append(opts[0].param_groups[0]['lr'])\n"
        "    return orig_valid(*a, **k)\n"
        "T.valid = spy_valid\n"
        "out_dir = Path(sys.argv[1])\n"
        "T.train_model(sys.argv[2:])\n"
        "rank = os.environ['RANK']\n"
        "(out_dir / f'rank_{rank}.json').write_text(json.dumps(lrs))\n"
    )
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        WANDB_MODE="disabled",
        ACCELERATE_USE_CPU="true",
        OMP_NUM_THREADS="2",
    )
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    result = subprocess.run(
        [
            sys.executable, "-m", "torch.distributed.run",
            "--nproc_per_node", "2",
            "--master_addr", "127.0.0.1",
            "--master_port", str(free_port()),
            str(runner),
            str(multi_dir),
            "--model_type", "mdx23c",
            "--config_path", "unused",
            "--data_path", str(train_dir),
            "--valid_path", str(valid_dir),
            "--results_path", str(multi_dir / "results"),
            "--use_mse_loss",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    rank0 = json.loads((multi_dir / "rank_0.json").read_text())
    rank1 = json.loads((multi_dir / "rank_1.json").read_text())
    assert rank0 == rank1
    assert rank0 == single_lrs


@pytest.mark.parametrize("ema_momentum", [0.0, 0.9])
def test_validation_runs_in_eval_mode_and_training_resumes_in_train_mode(
    tmp_path, monkeypatch, accelerate_train, ema_momentum
):
    train_accelerate, _ = accelerate_train
    model = TinyNet()
    in_valid = [False]
    train_bn_modes = []
    valid_records = []

    def train_hook(mod, _inp):
        if not in_valid[0]:
            train_bn_modes.append(mod.training)

    handle = model.bn.register_forward_pre_hook(train_hook)
    orig_valid = train_accelerate.valid

    def checked_valid(val_model, *args, **kwargs):
        before = {name: buf.clone() for name, buf in val_model.named_buffers()}
        seen_modes = []
        hooks = [
            sub.register_forward_pre_hook(lambda m, _i: seen_modes.append(m.training))
            for sub in val_model.modules()
            if isinstance(sub, (nn.BatchNorm1d, nn.Dropout))
        ]
        in_valid[0] = True
        try:
            res = orig_valid(val_model, *args, **kwargs)
        finally:
            in_valid[0] = False
            for h in hooks:
                h.remove()
        changed = [
            name for name, buf in val_model.named_buffers() if not torch.equal(before[name], buf)
        ]
        valid_records.append((seen_modes, changed))
        return res

    monkeypatch.setattr(train_accelerate, "valid", checked_valid)
    try:
        run_inprocess(
            tmp_path,
            monkeypatch,
            accelerate_train,
            model,
            make_config(num_epochs=2, ema_momentum=ema_momentum),
            extra_args=("--pre_valid",),
        )
    finally:
        handle.remove()

    assert len(valid_records) == 3
    for seen_modes, changed in valid_records:
        assert seen_modes and all(mode is False for mode in seen_modes)
        assert changed == []
    assert train_bn_modes == [True, True]
