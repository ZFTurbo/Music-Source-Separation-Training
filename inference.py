# coding: utf-8
__author__ = 'Roman Solovyev (ZFTurbo): https://github.com/ZFTurbo/'

import time
import librosa
import sys
import os
import glob
import torch
import soundfile as sf
import numpy as np
from tqdm.auto import tqdm
import torch.nn as nn

# Using the embedded version of Python can also correctly import the utils module.
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from utils.audio_utils import normalize_audio, denormalize_audio, draw_spectrogram
from utils.settings import get_model_from_config, get_subtracted_instrument, parse_args_inference
from utils.model_utils import bigshifts_wrapper
from utils.model_utils import prefer_target_instrument, apply_tta, load_start_checkpoint, compile_model, half_model

import warnings

warnings.filterwarnings("ignore")


def validate_selected_instruments(
    config: dict,
    selected_instruments: list[str],
    extract_instrumental: bool
) -> None:
    """
    Raise ValueError if any selected instrument is not produced by this config.

    'instrumental' counts as available when extract_instrumental is set.
    Only the config is needed, so this can run before the model is loaded.
    """
    available: list[str] = prefer_target_instrument(config)[:]
    if extract_instrumental and "instrumental" not in available:
        available.append("instrumental")
    unknown = [instr for instr in selected_instruments if instr not in available]
    if unknown:
        raise ValueError(f"Unknown instruments: {unknown}. Available: {available}")


def validate_removed_instruments(config: dict, removed_instruments: list[str]) -> None:
    """ Raise ValueError if these instruments can't be removed before separating the other ones. """
    validate_selected_instruments(config, removed_instruments, False)
    if set(removed_instruments) == set(prefer_target_instrument(config)):
        raise ValueError(f"No instrument is left to separate without {removed_instruments}")


def separate_track(
    model: "torch.nn.Module",
    args: "argparse.Namespace",
    config: dict,
    mix: np.ndarray,
    device: "torch.device",
    pbar: bool = False
) -> dict[str, np.ndarray]:
    """
    Separate one mixture of shape (channels, time) with the options of `args`.

    The instruments of `args.remove_first` are separated first and subtracted from the mixture.
    The other ones are then separated from what is left, where less can be mistaken for them.
    """

    def separate(audio):
        waveforms = bigshifts_wrapper(
            config,
            model,
            audio,
            device,
            model_type=args.model_type,
            pbar=pbar,
            bigshifts=args.bigshifts
        )
        # Apply test-time augmentation if enabled
        if args.use_tta:
            waveforms = apply_tta(
                config,
                model,
                audio,
                waveforms,
                device,
                args.model_type,
                bigshifts=args.bigshifts,
                pbar=pbar
            )
        return waveforms

    waveforms = separate(mix)
    remove_first = getattr(args, "remove_first", None)
    if remove_first:
        removed = {instr: waveforms[instr] for instr in remove_first}
        del waveforms  # don't keep the other stems twice during the second separation
        waveforms = {**separate(mix - sum(removed.values())), **removed}
    return waveforms


def run_folder(
    model: "torch.nn.Module",
    args: "argparse.Namespace",
    config: dict,
    device: "torch.device",
    verbose: bool = False,
    selected_instruments: list[str] | None = None
) -> None:
    """
    Process a folder of audio files for source separation.

    Parameters:
    ----------
    model : torch.nn.Module
        Pre-trained model for source separation.
    args : argparse.Namespace
        Arguments containing input folder, output folder, and processing options.
    config : dict
        Configuration object with audio and inference settings.
    device : torch.device
        Device for model inference (CPU or CUDA).
    verbose : bool, optional
        If True, prints detailed information during processing. Default is False.
    selected_instruments : list[str] | None, optional
        Write only these instruments ('instrumental' is allowed with --extract_instrumental).
        Default is None, which uses `args.instruments` if set, otherwise writes all instruments.
    """

    start_time = time.time()
    model.eval()

    # Recursively collect all files from input directory
    # (escape the folder so names like "Album [2024]" are not treated as glob patterns)
    mixture_paths = sorted(
        glob.glob(os.path.join(glob.escape(args.input_folder), "**/*.*"), recursive=True)
    )
    mixture_paths = [p for p in mixture_paths if os.path.isfile(p)]

    sample_rate: int = getattr(config.audio, "sample_rate", 44100)

    print(f"Total files found: {len(mixture_paths)}. Using sample rate: {sample_rate}")

    instruments: list[str] = prefer_target_instrument(config)[:]
    if selected_instruments is None:
        selected_instruments = getattr(args, "instruments", None)
    if selected_instruments is not None:
        validate_selected_instruments(config, selected_instruments, args.extract_instrumental)
    if getattr(args, "remove_first", None):
        validate_removed_instruments(config, args.remove_first)
    os.makedirs(args.store_dir, exist_ok=True)

    # Wrap paths with progress bar if not in verbose mode
    if not verbose:
        mixture_paths = tqdm(mixture_paths, desc="Total progress")

    # Determine whether to use detailed progress bar
    if args.disable_detailed_pbar:
        detailed_pbar = False
    else:
        detailed_pbar = True

    for path in mixture_paths:
        # Get relative path from input folder
        relative_path: str = os.path.relpath(path, args.input_folder)
        # Extract directory and file name
        dir_name: str = os.path.dirname(relative_path)
        file_name: str = os.path.splitext(os.path.basename(path))[0]

        try:
            mix, sr = librosa.load(path, sr=sample_rate, mono=False)
        except Exception as e:
            print(f"Cannot read track: {format(path)}")
            print(f"Error message: {str(e)}")
            continue

        # Convert mono audio to expected channel format if needed
        if len(mix.shape) == 1:
            mix = np.expand_dims(mix, axis=0)
            if "num_channels" in config.audio:
                if config.audio["num_channels"] == 2:
                    print("Convert mono track to stereo...")
                    mix = np.concatenate([mix, mix], axis=0)

        mix_orig = mix.copy()

        # Normalize input audio if enabled
        if "normalize" in config.inference:
            if config.inference["normalize"] is True:
                mix, norm_params = normalize_audio(mix)

        # Perform source separation
        waveforms_orig = separate_track(model, args, config, mix, device, pbar=detailed_pbar)

        # Denormalize output audio if normalization was applied
        if "normalize" in config.inference:
            if config.inference["normalize"] is True:
                for key in waveforms_orig:
                    waveforms_orig[key] = denormalize_audio(waveforms_orig[key], norm_params)

        # Extract instrumental track if requested
        if args.extract_instrumental:
            instr = get_subtracted_instrument(instruments)
            waveforms_orig["instrumental"] = mix_orig - waveforms_orig[instr]
            if "instrumental" not in instruments:
                instruments.append("instrumental")

        for instr in instruments:
            if selected_instruments is not None and instr not in selected_instruments:
                continue
            estimates = waveforms_orig[instr]

            peak: float = float(np.abs(estimates).max())
            if peak <= 1.0 and args.flac_file:
                codec = "flac"
            else:
                codec = "wav"

            subtype = args.pcm_type if peak <= 1.0 else 'FLOAT'

            # Generate output directory structure using relative paths
            dirnames, fname = format_filename(
                args.filename_template,
                instr=instr,
                start_time=int(start_time),
                file_name=file_name,
                dir_name=dir_name,
                model_type=args.model_type,
                model=os.path.splitext(
                    os.path.basename(args.start_check_point)
                )[0],
            )

            # Create output directory
            output_dir: str = os.path.join(args.store_dir, *dirnames)
            os.makedirs(output_dir, exist_ok=True)

            output_path: str = os.path.join(output_dir, f"{fname}.{codec}")
            sf.write(output_path, estimates.T, sr, subtype=subtype)

            # Draw and save spectrogram if enabled
            if args.draw_spectro > 0:
                output_img_path = os.path.join(output_dir, f"{fname}.jpg")
                draw_spectrogram(estimates.T, sr, args.draw_spectro, output_img_path)
                print("Wrote file:", output_img_path)

    print(f"Elapsed time: {time.time() - start_time:.2f} seconds.")

def format_filename(template, **kwargs):
    '''
    Formats a filename from a template. e.g "{file_name}/{instr}"
    Using slashes ('/') in template will result in directories being created
    Returns [dirnames, fname], i.e. an array of dir names and a single file name
    '''
    result = template
    for k, v in kwargs.items():
        result = result.replace(f"{{{k}}}", str(v))
    *dirnames, fname = result.split("/")
    return dirnames, fname

def proc_folder(dict_args):
    args = parse_args_inference(dict_args)
    device = "cpu"
    if args.force_cpu:
        device = "cpu"
    elif torch.cuda.is_available():
        print('CUDA is available, use --force_cpu to disable it.')
        device = f'cuda:{args.device_ids[0]}' if isinstance(args.device_ids, list) else f'cuda:{args.device_ids}'
    elif torch.backends.mps.is_available():
        device = "mps"

    print("Using device: ", device)

    model_load_start_time = time.time()
    torch.backends.cudnn.benchmark = True

    # LoRA weights of peft are made for the complete model
    needed_instruments = None if args.lora_checkpoint_peft else args.instruments
    if needed_instruments and args.remove_first:
        needed_instruments = [*needed_instruments, *args.remove_first]
    model, config = get_model_from_config(args.model_type, args.config_path, instruments=needed_instruments)
    if 'model_type' in config.training:
        args.model_type = config.training.model_type
    # Fail on a typo in the names of instruments before spending time on loading the checkpoint
    if args.instruments is not None:
        validate_selected_instruments(config, args.instruments, args.extract_instrumental)
    if args.remove_first:
        validate_removed_instruments(config, args.remove_first)
    if args.start_check_point:
        checkpoint = torch.load(args.start_check_point, weights_only=False, map_location='cpu')
        load_start_checkpoint(args, model, checkpoint, type_='inference', config=config)
        del checkpoint  # the weights are in the model now, don't keep them twice during the separation
    if args.lora_checkpoint_peft:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_checkpoint_peft)
        model = model.merge_and_unload()

    print("Instruments: {}".format(config.training.instruments))

    if getattr(args, 'half', False):
        if device.startswith('cuda'):
            model = half_model(model, config)
        else:
            print('Warning: --half is supported only for CUDA, ignore it')

    # in case multiple CUDA GPUs are used and --device_ids arg is passed
    if isinstance(args.device_ids, list) and len(args.device_ids) > 1 and not args.force_cpu:
        model = nn.DataParallel(model, device_ids=args.device_ids)

    model = model.to(device)

    if args.compile:
        if isinstance(model, nn.DataParallel) or device in ("cpu", "mps"):
            print('Warning: --compile is supported only for single CUDA GPU, ignore it')
        else:
            model = compile_model(model.eval())

    print("Model load time: {:.2f} sec".format(time.time() - model_load_start_time))

    run_folder(model, args, config, device, verbose=True, selected_instruments=args.instruments)


if __name__ == "__main__":
    proc_folder(None)
