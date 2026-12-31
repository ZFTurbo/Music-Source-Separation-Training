# coding: utf-8
__author__ = 'Roman Solovyev (ZFTurbo): https://github.com/ZFTurbo/'

import time
import librosa
import sys
import os
import glob
from collections import Counter, defaultdict
from contextlib import suppress

import torch
import soundfile as sf
import numpy as np
from tqdm.auto import tqdm
import torch.nn as nn

# Using the embedded version of Python can also correctly import the utils module.
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from utils.audio_utils import normalize_audio, denormalize_audio, draw_spectrogram, apply_mixture_consistency, \
    mono_to_stereo, silence_inaudible_parts
from utils.settings import SEPARATE_MASK_MODELS, get_model_from_config, get_subtracted_instrument, parse_args_inference
from utils.model_utils import bigshifts_wrapper
from utils.model_utils import prefer_target_instrument, apply_tta, load_start_checkpoint, compile_model, half_model

import warnings

warnings.filterwarnings("ignore")

# The other models are not tested on Intel GPUs, and stay on CPU. Mel-Band models even make the driver restart
# (Arc integrated graphics, PyTorch 2.15, Windows)
INTEL_GPU_MODELS = ("bs_roformer",)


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


def replace_chunk_settings(config: dict, num_overlap: float | None, chunk_size: int | None) -> None:
    """ Replace the settings of the config that are given on the command line. """
    if num_overlap is not None:
        # a ConfigDict refuses to replace an integer with another type
        if "num_overlap" in config.inference:
            del config.inference["num_overlap"]
        config.inference.num_overlap = num_overlap
    if chunk_size is not None:
        config.inference.chunk_size = chunk_size


def _default_output_dirs(paths: list[str], input_folder: str) -> dict[str, str]:
    """Keep subdirectories only for tracks with the same name."""
    by_name = defaultdict(list)
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        by_name[name.lower()].append(path)

    folders = {}
    for group in by_name.values():
        if len(group) == 1:
            continue
        # Ignore sidecars like song.txt here. The normal load reports unreadable files.
        tracks = {}
        for path in group:
            with suppress(Exception):
                librosa.get_samplerate(path)
                tracks[path] = os.path.splitext(os.path.relpath(path, input_folder))[0]
        if len(tracks) > 1:
            folders.update(tracks)

    # Distinguish formats in the same directory without taking a name like song_wav.
    counts = Counter(folder.lower() for folder in folders.values())
    reserved = by_name.keys() | counts.keys()
    for path, folder in folders.items():
        if counts[folder.lower()] > 1:
            folder += '_' + os.path.splitext(path)[1][1:]
            while folder.lower() in reserved:
                folder += '_'
            folders[path] = folder
            reserved.add(folder.lower())
    return folders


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
    if args.mix_consistency:
        print(f'Applying post-processing mixture consistency: type={args.mix_consistency}')

    instruments: list[str] = prefer_target_instrument(config)[:]
    if selected_instruments is None:
        selected_instruments = getattr(args, "instruments", None)
    if selected_instruments is not None:
        validate_selected_instruments(config, selected_instruments, args.extract_instrumental)
    os.makedirs(args.store_dir, exist_ok=True)

    default_dirs = _default_output_dirs(mixture_paths, args.input_folder) if args.filename_template is None else {}
    written = set()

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
            mix = mono_to_stereo(np.expand_dims(mix, axis=0), config)
            if mix.shape[0] == 2:
                print("Convert mono track to stereo...")

        mix_orig = mix.copy()

        # Normalize input audio if enabled
        if "normalize" in config.inference:
            if config.inference["normalize"] is True:
                mix, norm_params = normalize_audio(mix)

        # Perform source separation
        waveforms_orig = bigshifts_wrapper(
            config,
            model,
            mix,
            device,
            model_type=args.model_type,
            pbar=detailed_pbar,
            bigshifts=args.bigshifts
        )

        # Apply test-time augmentation if enabled
        if args.use_tta:
            waveforms_orig = apply_tta(
                config,
                model,
                mix,
                waveforms_orig,
                device,
                args.model_type,
                bigshifts=args.bigshifts,
                pbar=detailed_pbar
            )

        # Denormalize output audio if normalization was applied
        if "normalize" in config.inference:
            if config.inference["normalize"] is True:
                for key in waveforms_orig:
                    waveforms_orig[key] = denormalize_audio(waveforms_orig[key], norm_params)

        if args.mix_consistency:
            waveforms_orig = apply_mixture_consistency(
                waveforms_orig, mix_orig, method=args.mix_consistency,
                sample_rate=sample_rate,
                n_fft=2048, hop_length=512, device=device,
            )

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
            if getattr(args, "silence_threshold", None) is not None:
                estimates = silence_inaudible_parts(estimates, mix_orig, sample_rate, args.silence_threshold)

            peak: float = float(np.abs(estimates).max())
            if peak <= 1.0 and args.flac_file:
                codec = "flac"
            else:
                codec = "wav"

            subtype = args.pcm_type if peak <= 1.0 else 'FLOAT'

            # Generate output directory structure using relative paths
            dirnames, fname = format_filename(
                args.filename_template if args.filename_template is not None else '{file_name}/{instr}',
                instr=instr,
                start_time=int(start_time),
                file_name=default_dirs.get(path, file_name),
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
            if args.filename_template is not None:
                key = os.path.normpath(output_path).lower()
                if key in written:
                    print(f"Warning: overwriting {output_path}. Consider adding {{dir_name}} to --filename_template.")
                written.add(key)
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


def load_inference_checkpoint(path, *, selected_masks=False):
    """Defer reading unused mask weights until the selection hook has filtered the state dict."""
    if selected_masks and isinstance(path, (str, os.PathLike)):
        try:
            return torch.load(path, weights_only=False, map_location='cpu', mmap=True)
        except RuntimeError as error:
            # Older torch.save files cannot be mapped. Do not retry deserialization errors.
            if not str(error).startswith(('mmap can only be used with files saved with', 'unable to mmap')):
                raise
    return torch.load(path, weights_only=False, map_location='cpu')


def proc_folder(dict_args):
    args = parse_args_inference(dict_args)
    device = "cpu"
    if args.force_cpu:
        device = "cpu"
    elif torch.cuda.is_available():
        print('CUDA is available, use --force_cpu to disable it.')
        device = f'cuda:{args.device_ids[0]}' if isinstance(args.device_ids, list) else f'cuda:{args.device_ids}'
    elif args.model_type in INTEL_GPU_MODELS and torch.xpu.is_available():
        print('An Intel GPU is available, use --force_cpu to disable it.')
        device = "xpu"
    elif torch.backends.mps.is_available():
        device = "mps"

    print("Using device: ", device)

    model_load_start_time = time.time()
    torch.backends.cudnn.benchmark = True

    # LoRA weights of peft are made for the complete model, and mixture consistency compares
    # the mixture with the sum of all instruments
    needs_all_instruments = args.lora_checkpoint_peft or args.mix_consistency
    needed_instruments = None if needs_all_instruments else args.instruments
    model, config = get_model_from_config(args.model_type, args.config_path, instruments=needed_instruments)
    if 'model_type' in config.training:
        args.model_type = config.training.model_type
    # Fail on a typo in --instruments before spending time on loading the checkpoint
    if args.instruments is not None:
        validate_selected_instruments(config, args.instruments, args.extract_instrumental)
    replace_chunk_settings(config, args.num_overlap, args.chunk_size)
    if args.start_check_point:
        checkpoint = load_inference_checkpoint(
            args.start_check_point,
            selected_masks=bool(needed_instruments) and args.model_type in SEPARATE_MASK_MODELS,
        )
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
        if isinstance(model, nn.DataParallel) or device in ("cpu", "mps", "xpu"):
            print('Warning: --compile is supported only for single CUDA GPU, ignore it')
        else:
            model = compile_model(model.eval())

    print("Model load time: {:.2f} sec".format(time.time() - model_load_start_time))

    run_folder(model, args, config, device, verbose=True, selected_instruments=args.instruments)


if __name__ == "__main__":
    proc_folder(None)
