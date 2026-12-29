# coding: utf-8
"""
Write a smaller checkpoint, and its config, with only some instruments of a model.

The kept instruments give exactly the same result as with the complete model. It works for the models that
have one mask estimator per instrument: BS / Mel-Band Roformer and Conformer.

    python scripts/keep_instruments.py --model_type bs_roformer --config_path model.yaml \\
        --start_check_point model.ckpt --instruments piano --output_file piano.ckpt

This writes piano.ckpt and piano.yaml, to use like any other model.
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.model_utils import strip_compile_prefix
from utils.settings import load_config, select_instruments, select_mask_estimators


def keep_instruments(args: argparse.Namespace) -> None:
    output_file = Path(args.output_file)
    output_config = output_file.with_suffix('.yaml')
    for source, target in ((args.start_check_point, output_file), (args.config_path, output_config)):
        if Path(source).resolve() == target.resolve():
            raise ValueError(f"{target} would be overwritten, choose another --output_file")

    config = load_config(args.model_type, args.config_path)
    model_type = config.training.get('model_type', args.model_type)
    available = list(config.training.instruments)
    ids = select_instruments(model_type, config, args.instruments)
    if not ids:
        raise ValueError(f"Can't keep only {args.instruments} in this {model_type} model with {available}")

    weights = torch.load(args.start_check_point, map_location='cpu')
    for key in ('state', 'state_dict', 'model_state_dict'):  # training checkpoints have more than the weights
        weights = weights.get(key, weights)
    weights = strip_compile_prefix(dict(weights))
    select_mask_estimators(weights, ids)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, output_file)
    with open(output_config, 'w') as f:
        yaml.dump(config.to_dict(), f, sort_keys=False)
    print(f"{output_file}: {output_file.stat().st_size / 1e6:.0f} MB instead of"
          f" {Path(args.start_check_point).stat().st_size / 1e6:.0f} MB, with {', '.join(config.training.instruments)}")
    print(f"{output_config}: its config")


def parse_args(dict_args: Optional[Dict] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_type', type=str, required=dict_args is None, help="type of the model, e.g. bs_roformer")
    parser.add_argument('--config_path', type=str, required=dict_args is None, help="config of the complete model")
    parser.add_argument('--start_check_point', type=str, required=dict_args is None, help="complete checkpoint")
    parser.add_argument('--instruments', nargs='+', type=str, required=dict_args is None, help="instruments to keep")
    parser.add_argument('--output_file', type=str, required=dict_args is None,
                        help="checkpoint to write, the config is written next to it")
    if dict_args is None:
        return parser.parse_args()
    return argparse.Namespace(**{**vars(parser.parse_args([])), **dict_args})


if __name__ == '__main__':
    keep_instruments(parse_args())
