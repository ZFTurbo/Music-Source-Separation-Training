# coding: utf-8
__author__ = 'Roman Solovyev (ZFTurbo): https://github.com/ZFTurbo/'

import argparse
import json
import os
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from ml_collections import ConfigDict
from torch.optim import Adam, AdamW, SGD, RAdam, RMSprop
from torch.optim.swa_utils import AveragedModel
from tqdm.auto import tqdm
from typing import Dict, List, Tuple, Any, Union, Optional
import torch.distributed as dist
import shutil


def compile_model(model: torch.nn.Module, inplace: bool = False) -> torch.nn.Module:
    """
    Use torch.compile for faster inference and training (fuses elementwise ops: norms, rotary, gates, casts).

    For roformer-like models (layers + band_split + mask_estimators) submodules are compiled in place:
    all transformer blocks share one compiled graph, so compilation takes seconds instead of minutes
    (whole-model compile is only ~4% faster but needs ~1.5 min of tracing on every run).
    Shapes are static: demix pads every batch to `inference.batch_size`, so there are no recompilations.
    A model with its own `compile_blocks` method (stem_fission) chooses its submodules itself.
    inplace=True compiles other models in place too (state_dict keys stay the same, needed for training).
    Don't use it with DataParallel: replicas share the compiled function bound to the original module,
    so they would silently run the weights of the GPU 0 copy.
    """
    # triton builds its helper module with the compiler from CC env var; if it points to a missing
    # executable (e.g. "cc -mavx2" on Windows), drop it so triton uses its bundled TinyCC / MSVC
    cc = os.environ.get("CC")
    if cc and shutil.which(cc.split()[0]) is None:
        print(f"torch.compile: CC='{cc}' not found, ignore it for triton")
        os.environ.pop("CC")

    # persistent on-disk cache of compiled graphs and triton kernels (separate entries for each GPU arch),
    # so only the first run compiles from scratch. Can be overridden by setting env vars before the run.
    # Some imports already fill TORCHINDUCTOR_CACHE_DIR with torch default (temp dir), so replace the default too
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir
    if os.environ.get("TORCHINDUCTOR_CACHE_DIR") in (None, default_cache_dir()):
        code_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = code_root + '/.torch_compile_cache'
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    print(f"torch.compile cache dir: {os.environ['TORCHINDUCTOR_CACHE_DIR']}")

    if all(hasattr(model, name) for name in ("layers", "band_split", "mask_estimators")):
        print("Use torch.compile for model submodules (first batch will be slower due to compilation)")
        for layer in model.layers:
            for block in layer:
                block.compile(dynamic=False)
        model.band_split.compile(dynamic=False)
        for mask_estimator in model.mask_estimators:
            mask_estimator.compile(dynamic=False)
        model.compiled_submodules = True
        return model

    if hasattr(model, "compile_blocks"):
        print("Use torch.compile for model submodules (first batch will be slower due to compilation)")
        model.compile_blocks()
        model.compiled_submodules = True
        return model

    print("Use torch.compile for model (first batch will be slow due to compilation)")
    if inplace:
        model.compile(dynamic=False)
        model.compiled_submodules = True
        return model
    return torch.compile(model, dynamic=False)


def half_model(model: torch.nn.Module, config: ConfigDict) -> torch.nn.Module:
    """
    Run the network of roformer-like models (band_split -> layers -> mask_estimators) in pure fp16 for inference.

    Instead of autocast (use_amp) the weights and all activations of the network are fp16: no per-op casts and
    the residual stream / norms work on fp16 tensors (BS-Roformer 6 stems on A6000 with torch.compile:
    ~2% faster, ~6% less VRAM, same SDR).
    STFT / iSTFT stay in fp32: the band split input is cast to fp16 and the masks are cast back to fp32.
    Rotary embeddings stay in fp32: angles = position * freq lose precision in fp16 for positions above ~1000
    (-0.015 dB in fp16, totally broken output in bf16).
    Sets config.training.use_amp = False, so demix doesn't wrap the model into autocast.
    Call before compile_model / DataParallel. Other models are returned unchanged.

    A model with its own `half_inference` method (stem_fission) converts itself, to the precision that it needs.
    """
    if hasattr(model, "half_inference"):
        model.half_inference()
        config.training.use_amp = False
        return model

    if not all(hasattr(model, name) for name in ("layers", "band_split", "mask_estimators")):
        print("Warning: --half is supported only for roformer-like models (band_split, layers, mask_estimators), ignore it")
        return model

    print("Use fp16 for model network (STFT / iSTFT and rotary embeddings stay in fp32)")
    for name in ("band_split", "layers", "final_norm", "mask_estimators"):
        if hasattr(model, name):
            getattr(model, name).half()

    try:
        from rotary_embedding_torch import RotaryEmbedding
        for m in model.modules():
            if isinstance(m, RotaryEmbedding):
                m.float()
    except ImportError:
        pass

    model.band_split.register_forward_pre_hook(_half_input_hook)
    for mask_estimator in model.mask_estimators:
        mask_estimator.register_forward_hook(_float_output_hook)

    config.training.use_amp = False
    return model


# module-level hooks (not lambdas), so a half model can be pickled for multi-GPU validation processes
def _half_input_hook(module, args):
    return (args[0].half(),) + tuple(args[1:])


def _float_output_hook(module, args, output):
    return output.float()


def is_compiled_model(model: torch.nn.Module) -> bool:
    model = getattr(model, "module", model)  # DDP / DataParallel wrapper
    return hasattr(model, "_orig_mod") or getattr(model, "compiled_submodules", False)


def bigshifts_wrapper(
    config: ConfigDict,
    model: torch.nn.Module,
    mix: torch.Tensor,
    device: torch.device,
    model_type: str,
    pbar: bool = False,
    bigshifts: int = 1
) -> Dict[str, np.ndarray]:
    """BigShifts wrapper for inference-time demixing."""

    should_print = not dist.is_initialized() or dist.get_rank() == 0

    if bigshifts <= 0:
        bigshifts = 1

    if isinstance(mix, torch.Tensor):
        mix = mix.detach().cpu().numpy()
    mix = np.ascontiguousarray(mix)  # torch can't read a reversed view

    shift_in_samples = mix.shape[1] // bigshifts
    shifts = [x * shift_in_samples for x in range(bigshifts)]
    results = {}

    if pbar and should_print:
        shifts_iterator = tqdm(shifts, desc="BigShifts passes...", leave=False)
    else:
        shifts_iterator = shifts

    # with many instruments the results of a song take several GB: add them up instead of keeping every
    # pass, and don't copy them when there is no shift
    for shift in shifts_iterator:
        shifted_mix = np.concatenate((mix[:, -shift:], mix[:, :-shift]), axis=-1) if shift else mix
        sources = demix(config, model, shifted_mix, device, model_type, pbar)

        for k, v in sources.items():
            if shift:
                v = np.concatenate((v[..., shift:], v[..., :shift]), axis=-1)
            if k in results:
                results[k] += v
            else:
                results[k] = v

    if bigshifts > 1:
        for v in results.values():
            v /= bigshifts

    return results


def demix(
    config: ConfigDict,
    model: torch.nn.Module,
    mix: torch.Tensor,
    device: torch.device,
    model_type: str,
    pbar: bool = False
) -> Dict[str, np.ndarray]:
    """
    Perform audio source separation with a given model.

    Supports both Demucs-specific and generic processing modes, including
    overlapping chunk-based inference with optional progress bar display.
    Handles padding, fading, and batching to reduce artifacts during separation.

    Args:
        config (ConfigDict): Configuration object with audio and inference
            parameters (chunk size, overlap, batch size, etc.).
        model (torch.nn.Module): Source separation model for inference.
        mix (torch.Tensor): Input audio tensor of shape (channels, time).
        device (torch.device): Device on which to run inference (CPU or CUDA).
        model_type (str): Type of model (e.g., 'htdemucs', 'mdx23c') that
            determines processing mode.
        pbar (bool, optional): If True, show a progress bar during chunk
            processing. Defaults to False.

    Returns:
        Dict[str, np.ndarray]: Dictionary mapping instrument names to
        separated waveforms.
    """

    should_print = not dist.is_initialized() or dist.get_rank() == 0

    mix = torch.tensor(mix, dtype=torch.float32)

    if model_type == 'htdemucs':
        mode = 'demucs'
        num_instruments = len(config.training.instruments)
    else:
        mode = 'generic'
        num_instruments = len(prefer_target_instrument(config))

    # keep whole track and accumulators on GPU (avoids per chunk transfers and slow CPU accumulation)
    acc_device = _get_accumulation_device(device, (num_instruments + 1) * mix.numel() * 4 * 1.5)
    mix = mix.to(acc_device)

    # inference.extend_edges: false (generic mode): the track is not extended by reflection, and the last chunk
    # is moved back to end with the track, instead of being padded
    extend_edges = mode == 'demucs' or 'extend_edges' not in config.inference or config.inference.extend_edges

    # Define processing parameters based on the mode
    if mode == 'demucs':
        chunk_size = config.training.samplerate * config.training.segment
        step = _get_step(chunk_size, config.inference.num_overlap)
    else:
        if 'chunk_size' in config.inference:
            chunk_size = config.inference.chunk_size
        else:
            chunk_size = config.audio.chunk_size

        step = _get_step(chunk_size, config.inference.num_overlap)
        border = chunk_size - step
        # chunks that overlap by less than a tenth are crossfaded on the whole overlap
        fade_size = min(chunk_size // 10, border) if border > 0 else chunk_size // 10
        length_init = mix.shape[-1]
        if border > 0:
            windowing_array = _getWindowingArray(chunk_size, fade_size).to(acc_device)
        else:
            # Chunks do not overlap, so there is nothing to crossfade with
            windowing_array = torch.ones(chunk_size, device=acc_device)
        # Add padding for generic mode to handle edge artifacts
        add_border = extend_edges and length_init > 2 * border and border > 0
        if add_border:
            mix = nn.functional.pad(mix, (border, border), mode="reflect")

    if extend_edges:
        starts = list(range(0, mix.shape[1], step))
    else:
        last_start = max(0, mix.shape[1] - chunk_size)
        starts = [*range(0, last_start, step), last_start]

    batch_size = config.inference.batch_size
    pad_batch = is_compiled_model(model)

    use_amp = getattr(config.training, 'use_amp', True)
    from utils.settings import get_amp_dtype

    with torch.autocast(device_type='cuda', dtype=get_amp_dtype(config), enabled=use_amp):
        # no_grad, not inference_mode: during training validation the model fills its lazy caches
        # (rotary 'cached_freqs'), and inference tensors there break the next compiled training backward
        with torch.no_grad():
            # Initialize result and counter tensors (counter is the same for all instruments and channels)
            req_shape = (num_instruments,) + mix.shape
            result = torch.zeros(req_shape, dtype=torch.float32, device=acc_device)
            counter = torch.zeros(mix.shape[-1], dtype=torch.float32, device=acc_device)

            batch_data = []
            batch_locations = []
            if pbar and should_print:
                progress_bar = tqdm(
                    total=mix.shape[1], desc="Processing audio chunks", leave=False
                )
            else:
                progress_bar = None

            for i in starts:
                # Extract chunk and apply padding if necessary
                part = mix[:, i:i + chunk_size].to(device)
                chunk_len = part.shape[-1]
                if mode == "generic" and extend_edges and chunk_len > chunk_size // 2:
                    pad_mode = "reflect"
                else:
                    pad_mode = "constant"
                part = nn.functional.pad(part, (0, chunk_size - chunk_len), mode=pad_mode, value=0)

                batch_data.append(part)
                batch_locations.append((i, chunk_len))

                # Process batch if it's full or the end is reached
                if len(batch_data) >= batch_size or i == starts[-1]:
                    arr = torch.stack(batch_data, dim=0)
                    if pad_batch and arr.shape[0] < batch_size:
                        # keep batch shape constant for compiled model (avoid recompilation)
                        arr = nn.functional.pad(arr, (0, 0, 0, 0, 0, batch_size - arr.shape[0]))
                    x = model(arr).to(acc_device, torch.float32)
                    if x.ndim == 3 and model_type in ("bs_roformer_official", "mel_roformer_official"):
                        x = x.unsqueeze(1)

                    for j, (start, seg_len) in enumerate(batch_locations):
                        if mode == "generic":
                            first = start == 0
                            last = start == starts[-1]
                            window = windowing_array.clone() if fade_size and (first or last) else windowing_array
                            if fade_size and first:
                                window[:fade_size] = 1
                            if fade_size and last:
                                window[-fade_size:] = 1
                            result[..., start:start + seg_len] += x[j, ..., :seg_len] * window[..., :seg_len]
                            counter[start:start + seg_len] += window[..., :seg_len]
                        else:
                            result[..., start:start + seg_len] += x[j, ..., :seg_len]
                            counter[start:start + seg_len] += 1.0

                    batch_data.clear()
                    batch_locations.clear()

                if progress_bar:
                    progress_bar.update(step)

            if progress_bar:
                progress_bar.close()

            # Compute final estimated sources
            estimated_sources = result.div_(counter)

            # Remove padding for generic mode
            if mode == "generic":
                if add_border:
                    estimated_sources = estimated_sources[..., border:-border]

            # nan_to_num on accumulation device (GPU) is much faster than numpy on CPU (~0.1 sec for a 1 min track)
            estimated_sources = estimated_sources.nan_to_num_(nan=0.0).cpu().numpy()

    # Return the result as a dictionary
    if mode == "demucs":
        instruments = config.training.instruments
    else:
        instruments = prefer_target_instrument(config)

    return {k: v for k, v in zip(instruments, estimated_sources)}


def initialize_model_and_device(model: torch.nn.Module, device_ids: List[int]) ->\
        Tuple[Union[torch.device, str], torch.nn.Module]:
    """
    Move a model to the correct computation device and wrap with DataParallel if needed.

    Selects GPU(s) if CUDA is available; otherwise defaults to CPU. If multiple
    GPU IDs are provided, wraps the model with `nn.DataParallel` for multi-GPU
    execution.

    Args:
        model (torch.nn.Module): PyTorch model to be initialized.
        device_ids (List[int]): List of GPU device IDs to use. If length > 1,
            the model will be wrapped with DataParallel.

    Returns:
        Tuple[Union[torch.device, str], torch.nn.Module]: A tuple containing:
            - The computation device (`torch.device` or "cpu").
            - The model moved to that device (wrapped in DataParallel if applicable).
    """

    if torch.cuda.is_available():
        if len(device_ids) <= 1:
            device = torch.device(f'cuda:{device_ids[0]}')
            model = model.to(device)
        else:
            device = torch.device(f'cuda:{device_ids[0]}')
            model = nn.DataParallel(model, device_ids=device_ids).to(device)
    else:
        device = 'cpu'
        model = model.to(device)
        print("CUDA is not available. Running on CPU.")

    return device, model


def get_optimizer(config: ConfigDict, model: torch.nn.Module) -> torch.optim.Optimizer:
    """
    Create and configure an optimizer for training.

    Selects the optimizer type based on `config.training.optimizer` and applies
    the corresponding parameters, including support for advanced optimizers
    such as Muon, Prodigy, and 8-bit AdamW. Handles parameter group separation
    for specialized optimizers (e.g., Muon vs. Adam parameters).

    Args:
        config (ConfigDict): Training configuration containing optimizer type,
            learning rate, and optional optimizer-specific parameters.
        model (torch.nn.Module): Model whose parameters will be optimized.

    Returns:
        torch.optim.Optimizer: Initialized optimizer ready for training.

    Raises:
        ValueError: If required optimizer configuration is missing (e.g., for Muon).
        SystemExit: If an unknown optimizer name is encountered.
    """

    should_print = not dist.is_initialized() or dist.get_rank() == 0
    optim_params = dict()
    if 'optimizer' in config:
        optim_params = dict(config['optimizer'])
        if config.training.optimizer != 'muon' and should_print:
            print(f'Optimizer params from config:\n{optim_params}')

    name_optimizer = getattr(config.training, 'optimizer',
                             'No optimizer in config')

    if name_optimizer == 'adam':
        optimizer = Adam(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == 'adamw':
        optimizer = AdamW(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == 'radam':
        optimizer = RAdam(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == 'rmsprop':
        optimizer = RMSprop(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == 'prodigy':
        # In-repo multi-tensor version of prodigyopt 1.1.2 (same math and checkpoint state, much faster step);
        # prodigyopt itself is only needed for FSDP
        if optim_params.get('fsdp_in_use', False):
            from prodigyopt import Prodigy
        else:
            from utils.prodigy import Prodigy
        # you can choose weight decay value based on your problem, 0 by default
        # We recommend using lr=1.0 (default) for all networks.
        optimizer = Prodigy(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == 'adamw8bit':
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == 'muon':
        from .muon import Muon as Muon
        if should_print:
            print("Using Muon optimizer with AdamW-like branch for non-muon params.")
        muon_params = [p for p in model.parameters() if p.ndim >= 2]
        adam_params = [p for p in model.parameters() if p.ndim < 2]

        if not hasattr(config, 'optimizer') or 'muon_group' not in config.optimizer or 'adam_group' not in config.optimizer:
            raise ValueError("For the 'muon' optimizer, the config must have an 'optimizer' section "
                             "with 'muon_group' and 'adam_group' dictionaries.")

        muon_group_config = dict(config.optimizer.muon_group)
        adam_group_config = dict(config.optimizer.adam_group)

        muon_group_config.setdefault('weight_decouple', True)
        adam_group_config.setdefault('weight_decouple', True)

        if should_print:
            print(f"Muon group params: {muon_group_config}")
            print(f"Adam group params: {adam_group_config}")

        param_groups = [
            dict(params=muon_params, use_muon=True,  **muon_group_config),
            dict(params=adam_params, use_muon=False, **adam_group_config),
        ]
        optimizer = Muon(param_groups)
    elif name_optimizer == 'adago':
        from .muon import AdaGO as AdaGO
        if should_print:
            print("Using AdaGO optimizer with AdamW-like branch for non-muon params.")
        muon_params = [p for p in model.parameters() if p.ndim >= 2]
        adam_params = [p for p in model.parameters() if p.ndim < 2]

        if not hasattr(config, 'optimizer') or 'muon_group' not in config.optimizer or 'adam_group' not in config.optimizer:
            raise ValueError("For 'adago', the config must have an 'optimizer' section with 'muon_group' and 'adam_group' dictionaries.")

        muon_group_config = dict(config.optimizer.muon_group)
        adam_group_config = dict(config.optimizer.adam_group)

        muon_group_config.setdefault('weight_decouple', True)
        adam_group_config.setdefault('weight_decouple', True)

        if should_print:
            print(f"AdaGO muon group params: {muon_group_config}")
            print(f"AdaGO adam group params: {adam_group_config}")

        param_groups = [
            dict(params=muon_params, use_muon=True,  **muon_group_config),
            dict(params=adam_params, use_muon=False, **adam_group_config),
        ]
        optimizer = AdaGO(param_groups)
    return optimizer


def normalize_batch(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply mean-variance normalization to a pair of tensors.

    Computes the mean and standard deviation from `x` and normalizes both `x`
    and `y` using those statistics. This ensures the two tensors are scaled
    consistently.

    Args:
        x (torch.Tensor): Input tensor used to compute normalization statistics.
        y (torch.Tensor): Input tensor normalized using the same statistics as `x`.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Normalized tensors `(x, y)`.
    """

    mean = x.mean()
    std = x.std()
    if std != 0:
        x = (x - mean) / std
        y = (y - mean) / std
    return x, y


def apply_tta(
    config,
    model: torch.nn.Module,
    mix: torch.Tensor,
    waveforms_orig: Dict[str, np.ndarray],
    device: torch.device,
    model_type: str,
    bigshifts: int = 1,
    pbar: bool = False
) -> Dict[str, np.ndarray]:
    """
    Enhance source separation results using Test-Time Augmentation (TTA).

    Applies augmentations such as channel reversal and polarity inversion to
    the input mixture, reprocesses with the model, and combines the results
    with the original predictions by averaging.

    Args:
        config: Configuration object with model and inference parameters.
        model (torch.nn.Module): Trained source separation model.
        mix (torch.Tensor): Input mixture tensor of shape (channels, time).
        waveforms_orig (Dict[str, torch.Tensor]): Dictionary of separated
            sources before augmentation.
        device (torch.device): Computation device (CPU or CUDA).
        model_type (str): Model type identifier used for demixing.

    Returns:
        Dict[str, torch.Tensor]: Dictionary of separated sources after applying TTA.
    """

    # Create augmentations: channel inversion and polarity inversion
    track_proc_list = [mix[::-1].copy(), -1.0 * mix.copy()]

    # Process each augmented mixture
    for i, augmented_mix in enumerate(track_proc_list):
        waveforms = bigshifts_wrapper(
            config,
            model,
            augmented_mix,
            device,
            model_type=model_type,
            bigshifts=bigshifts,
            pbar=pbar
        )
        for el in waveforms:
            if i == 0:
                waveforms_orig[el] += waveforms[el][::-1].copy()
            else:
                waveforms_orig[el] -= waveforms[el]

    # Average the results across augmentations
    for el in waveforms_orig:
        waveforms_orig[el] /= len(track_proc_list) + 1

    return waveforms_orig


def _get_accumulation_device(device: Union[torch.device, str], required_bytes: float) -> torch.device:
    """
    Choose device to store the whole track and overlap-add accumulators in demix.

    Use the CUDA device if the buffers take less than half of its available memory
    (free + cached by PyTorch allocator), otherwise fall back to CPU (e.g. for very long tracks).
    """
    device = torch.device(device)
    if device.type != 'cuda':
        return torch.device('cpu')
    free, _ = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return device if required_bytes < 0.5 * available else torch.device('cpu')


def _get_step(chunk_size: int, num_overlap: Union[int, float]) -> int:
    """
    Distance between the starts of two chunks, so that every sample is processed `num_overlap` times on average.

    2 means that chunks overlap by a half, 1.1 that they overlap by about a tenth of their size.
    """
    if num_overlap < 1:
        raise ValueError(f"num_overlap is {num_overlap}, but it can't be below 1: some samples would be skipped")
    return int(chunk_size // num_overlap)


def _getWindowingArray(window_size: int, fade_size: int) -> torch.Tensor:
    """
    Generate a windowing array with a linear fade-in at the beginning and a fade-out at the end.

    This function creates a window of size `window_size` where the first `fade_size` elements
    linearly increase from 0 to 1 (fade-in) and the last `fade_size` elements linearly decrease
    from 1 to 0 (fade-out). The middle part of the window is filled with ones.

    Parameters:
    ----------
    window_size : int
        The total size of the window.
    fade_size : int
        The size of the fade-in and fade-out regions.

    Returns:
    -------
    torch.Tensor
        A tensor of shape (window_size,) containing the generated windowing array.

    Example:
    -------
    If `window_size=10` and `fade_size=3`, the output will be:
    tensor([0.0000, 0.5000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 0.5000, 0.0000])
    """

    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)

    window = torch.ones(window_size)
    window[-fade_size:] = fadeout
    window[:fade_size] = fadein
    return window


def prefer_target_instrument(config: ConfigDict) -> List[str]:
    """
        Return the list of target instruments based on the configuration.
        If a specific target instrument is specified in the configuration,
        it returns a list with that instrument. Otherwise, it returns the list of instruments.

        Parameters:
        ----------
        config : ConfigDict
            Configuration object containing the list of instruments or the target instrument.

        Returns:
        -------
        List[str]
            A list of target instruments.
        """
    if getattr(config.training, 'target_instrument', None):
        return [config.training.target_instrument]
    else:
        return config.training.instruments


def strip_compile_prefix(state_dict: dict) -> dict:
    """
    Remove the `_orig_mod.` parts that torch.compile (not in place) adds to state_dict keys,
    e.g. "blocks.0._orig_mod.time_block.norm1.scale" -> "blocks.0.time_block.norm1.scale".
    Without it such checkpoints load silently without these weights in train mode and fail in valid mode.
    """
    if not any('_orig_mod.' in k for k in state_dict):
        return state_dict
    return {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}


def unwrap_release_checkpoint(checkpoint: dict) -> dict:
    """
    Return the state dict of a DeFormer release checkpoint, or `checkpoint` unchanged.

    DeFormer releases (https://huggingface.co/facebook/DeFormer) are saved as
    {"format_version": 1, "config": {...}, "model": state_dict}.
    """
    if isinstance(checkpoint, dict) and 'format_version' in checkpoint and isinstance(checkpoint.get('model'), dict):
        return checkpoint['model']
    return checkpoint


def load_not_compatible_weights(model: torch.nn.Module, old_model: dict, verbose: bool = False) -> None:
    """
    Load a possibly incompatible state dict into `model` with best-effort matching.

    Accepts either a raw state_dict or a checkpoint dict with weights under "state" or "state_dict".
    For each param/buffer in `model`: if the name exists and shapes match → copy;
    if ndim matches but shapes differ → zero-pad/crop the source to fit the target;
    if the name is missing or ndim differs → skip. Optional logging on rank 0 when `verbose=True`.

    Args:
        model: Target PyTorch module.
        old_model: Source weights (state_dict or checkpoint dict).
        verbose: Print brief load decisions.

    Returns:
        None
    """

    should_print = verbose and (not dist.is_initialized() or dist.get_rank() == 0)

    new_model = model.state_dict()

    if 'state' in old_model:
        # Fix for htdemucs weights loading
        old_model = old_model['state']
    if 'state_dict' in old_model:
        # Fix for apollo weights loading
        old_model = old_model['state_dict']
    if 'model_state_dict' in old_model:
        # Fix for full_check_point
        old_model = old_model['model_state_dict']
    old_model = unwrap_release_checkpoint(old_model)
    old_model = strip_compile_prefix(old_model)

    missing, skipped, resized = [], [], []
    for el in new_model:
        if el in old_model:
            if should_print:
                print(f'Match found for {el}!')
            if new_model[el].shape == old_model[el].shape:
                if should_print:
                    print('Action: Just copy weights!')
                new_model[el] = old_model[el]
            else:
                if len(new_model[el].shape) != len(old_model[el].shape):
                    skipped.append(el)
                    if should_print:
                        print('Action: Different dimension! Too lazy to write the code... Skip it')
                else:
                    resized.append(el)
                    if should_print:
                        print(f'Shape is different: {tuple(new_model[el].shape)} != {tuple(old_model[el].shape)}')
                    ln = len(new_model[el].shape)
                    max_shape = []
                    slices_old = []
                    slices_new = []
                    for i in range(ln):
                        max_shape.append(max(new_model[el].shape[i], old_model[el].shape[i]))
                        slices_old.append(slice(0, old_model[el].shape[i]))
                        slices_new.append(slice(0, new_model[el].shape[i]))
                    # print(max_shape)
                    # print(slices_old, slices_new)
                    slices_old = tuple(slices_old)
                    slices_new = tuple(slices_new)
                    max_matrix = np.zeros(max_shape, dtype=np.float32)
                    for i in range(ln):
                        max_matrix[slices_old] = old_model[el].cpu().numpy()
                    max_matrix = torch.from_numpy(max_matrix)
                    new_model[el] = max_matrix[slices_new]
        else:
            missing.append(el)
            if should_print:
                print(f'Match not found for {el}!')
    model.load_state_dict(
        new_model
    )
    report_partial_load(new_model, old_model, missing, skipped, resized)


def report_partial_load(new_model: dict, old_model: dict, missing: List[str], skipped: List[str],
                        resized: List[str], max_names: int = 5) -> None:
    """
    Warn (rank 0, always, not only with verbose) when the tolerant load did not copy every tensor of the model:
    otherwise training silently starts from random weights for these layers (e.g. a "module." prefix
    from DataParallel or another naming scheme in the checkpoint).
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    unused = [k for k in old_model if k not in new_model]
    if not (missing or skipped or resized or unused):
        return

    def names(keys):
        return ', '.join(keys[:max_names]) + (f', ... (+{len(keys) - max_names})' if len(keys) > max_names else '')

    loaded = len(new_model) - len(missing) - len(skipped)
    print(f'Warning: checkpoint loaded partially: {loaded}/{len(new_model)} model tensors taken from it')
    if missing:
        print(f'  Not found in checkpoint, left as initialized: {len(missing)}: {names(missing)}')
    if skipped:
        print(f'  Different number of dimensions, left as initialized: {len(skipped)}: {names(skipped)}')
    if resized:
        print(f'  Different shape, zero-padded/cropped: {len(resized)}: {names(resized)}')
    if unused:
        print(f'  Checkpoint tensors not used by the model: {len(unused)}: {names(unused)}')


def load_lora_weights(model: torch.nn.Module, lora_path: str, device: str = 'cpu') -> None:
    """
    Load LoRA weights into a model.
    This function updates the given model with LoRA-specific weights from the specified checkpoint file.
    It does not require the checkpoint to match the model's full state dictionary, as only LoRA layers are updated.
    Accepts a bare LoRA state dict or a train.py checkpoint (weights under 'model_state_dict'), and strips the
    'module.' prefix that DataParallel/DDP runs leave on the keys. The LoRA layers must already be bound.

    Parameters:
    ----------
    model : Module
        The PyTorch model into which the LoRA weights will be loaded.
    lora_path : str
        Path to the LoRA checkpoint file.
    device : str, optional
        The device to load the weights onto, by default 'cpu'. Common values are 'cpu' or 'cuda'.

    Returns:
    -------
    None
        The model is updated in place.

    Raises:
    ------
    RuntimeError
        If the file has no LoRA weights, some of its weights have no matching layer in the model,
        or some LoRA layers of the model get no weights from it.
    """
    lora_state_dict = torch.load(lora_path, map_location=device, weights_only=False)
    if 'model_state_dict' in lora_state_dict:
        # Checkpoints saved by train.py keep the LoRA weights under 'model_state_dict'
        lora_state_dict = lora_state_dict['model_state_dict']
    # DataParallel/DDP runs save the keys with a 'module.' prefix
    lora_state_dict = {k.removeprefix('module.'): v for k, v in lora_state_dict.items()}
    if not any('lora_' in k for k in lora_state_dict):
        raise RuntimeError(f"No LoRA weights found in {lora_path}.")
    result = model.load_state_dict(lora_state_dict, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            f"{len(result.unexpected_keys)} weights in {lora_path} have no matching layer in the model "
            f"(e.g. {result.unexpected_keys[0]}). Check that the 'lora' section of the config matches the one used in training."
        )
    missing_lora_keys = [k for k in result.missing_keys if 'lora_' in k]
    if missing_lora_keys:
        raise RuntimeError(
            f"{len(missing_lora_keys)} LoRA weights of the model are not in {lora_path} "
            f"(e.g. {missing_lora_keys[0]}). Check that the LoRA checkpoint was trained with this model and config."
        )


def get_lora(args, config, model):
    should_print = not dist.is_initialized() or dist.get_rank() == 0
    # train.py only applies a LoRA checkpoint when LoRA training is on
    if args.lora_checkpoint_loralib and not args.train_lora_loralib and should_print:
        print('Warning: --lora_checkpoint_loralib only works together with --train_lora_loralib, ignore it')
    if args.lora_checkpoint_peft and not args.train_lora_peft and should_print:
        print('Warning: --lora_checkpoint_peft only works together with --train_lora_peft, ignore it')
    if args.train_lora_loralib:
        import loralib as lora
        model = bind_lora_to_model(config, model)
        if args.lora_checkpoint_loralib:
            if should_print:
                print(f"Loading LoRA weights from: {args.lora_checkpoint_loralib}")
            load_lora_weights(model, args.lora_checkpoint_loralib)
        lora.mark_only_lora_as_trainable(model)
    if args.train_lora_peft:
        if args.lora_checkpoint_peft:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.lora_checkpoint_peft)
            for name, param in model.named_parameters():
                if 'lora' in name.lower():
                    param.requires_grad = True
        else:
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                **config['lora']
            )
            model = get_peft_model(model, lora_config)
    return model


def load_start_checkpoint(args: argparse.Namespace,
                          model: torch.nn.Module,
                          old_model,
                          type_: str = 'train',
                          config=None) -> None:
    """
    Load an initial checkpoint into `model`.

    For `type_ == "train"`, performs a tolerant load using `old_model` (a state dict or a
    checkpoint dict) via `load_not_compatible_weights`, allowing partial shape mismatches.
    For other modes, loads a strict state dict from `args.start_check_point`, with special
    handling for HTDemucs/Apollo checkpoints (keys under "state"/"state_dict"). If
    `args.lora_checkpoint_loralib` is set, LoRA layers are bound using `config` and their
    weights are applied after the base load (for training this is done in `get_lora`).

    Args:
        args: Namespace with at least `start_check_point`, `model_type`, and optionally `lora_checkpoint_loralib`.
        model: Target PyTorch module to receive weights.
        old_model: Source weights for tolerant loading in train mode (state dict or checkpoint dict).
        type_: Loading strategy; "train" uses tolerant loading, otherwise strict loading from path.
        config: Model config; its 'lora' section is needed when `args.lora_checkpoint_loralib` is set.

    Returns:
        None
    """
    should_print = not dist.is_initialized() or dist.get_rank() == 0

    if should_print:
        print(f'Start from checkpoint: {args.start_check_point}')
    if type_ in ['train']:
        if not args.load_only_compatible_weights:
            load_not_compatible_weights(model, old_model, verbose=False)
        else:
            model.load_state_dict(strip_compile_prefix(torch.load(args.start_check_point)))
    else:
        device = 'cpu'
        if args.model_type in ['htdemucs', 'apollo']:
            old_model = torch.load(args.start_check_point, map_location=device, weights_only=False)
            # Fix for htdemucs pretrained models
            if 'state' in old_model:
                old_model = old_model['state']
            # Fix for apollo pretrained models
            if 'state_dict' in old_model:
                old_model = old_model['state_dict']
        else:
            if 'state' in old_model:
                # Fix for htdemucs weights loading
                old_model = old_model['state']
            if 'state_dict' in old_model:
                # Fix for apollo weights loading
                old_model = old_model['state_dict']
            if 'model_state_dict' in old_model:
                # Fix for full_check_point
                old_model = old_model['model_state_dict']
            old_model = unwrap_release_checkpoint(old_model)
        model.load_state_dict(strip_compile_prefix(old_model))

    if args.lora_checkpoint_loralib and type_ != 'train':
        if should_print:
            print(f"Loading LoRA weights from: {args.lora_checkpoint_loralib}")
        if config is None:
            raise ValueError("load_start_checkpoint needs the model config to bind LoRA layers for --lora_checkpoint_loralib")
        # The LoRA layers have to exist before their weights can be loaded
        bind_lora_to_model(config, model)
        load_lora_weights(model, args.lora_checkpoint_loralib)


def bind_lora_to_model(config: Dict[str, Any], model: nn.Module) -> nn.Module:
    """
    Replaces specific layers in the model with LoRA-extended versions.

    Parameters:
    ----------
    config : Dict[str, Any]
        Configuration containing parameters for LoRA. It should include a 'lora' key with parameters for `lora.Linear`.
    model : nn.Module
        The original model in which the layers will be replaced.

    Returns:
    -------
    nn.Module
        The modified model with the replaced layers.
    """

    if 'lora' not in config:
        raise ValueError("Configuration must contain the 'lora' key with parameters for LoRA.")

    import loralib as lora

    replaced_layers = 0  # Counter for replaced layers
    should_print = not dist.is_initialized() or dist.get_rank() == 0

    for name, module in model.named_modules():
        hierarchy = name.split('.')
        layer_name = hierarchy[-1]

        # Check if this is the target layer to replace (and layer_name == 'to_qkv')
        if isinstance(module, nn.Linear):
            try:
                # Get the parent module
                parent_module = model
                for submodule_name in hierarchy[:-1]:
                    parent_module = getattr(parent_module, submodule_name)

                # Replace the module with LoRA-enabled layer
                setattr(
                    parent_module,
                    layer_name,
                    lora.Linear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        bias=module.bias is not None,
                        **config['lora']
                    )
                )
                # Keep the pretrained weight/bias (lora_A/lora_B stay at their init)
                getattr(parent_module, layer_name).load_state_dict(module.state_dict(), strict=False)
                replaced_layers += 1  # Increment the counter

            except Exception as e:
                if should_print:
                    print(f"Error replacing layer {name}: {e}")

    if replaced_layers == 0 and should_print:
        print("Warning: No layers were replaced. Check the model structure and configuration.")
    elif should_print:
        print(f"Number of layers replaced with LoRA: {replaced_layers}")

    return model


def log_model_info(model: torch.nn.Module, results_path=None):
    """Log comprehensive model information"""
    model_info = {
        "timestamp": datetime.now().isoformat(),
        "model_class": model.__class__.__name__,
        "model_module": model.__class__.__module__,
    }

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_info["parameters"] = {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params,
        "total_millions": round(total_params / 1e6, 2),
        "trainable_millions": round(trainable_params / 1e6, 2),
    }

    # Get model size in memory
    param_size = 0
    buffer_size = 0

    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    model_size_mb = (param_size + buffer_size) / 1024 / 1024

    model_info["memory"] = {
        "parameters_mb": round(param_size / 1024 / 1024, 2),
        "buffers_mb": round(buffer_size / 1024 / 1024, 2),
        "total_mb": round(model_size_mb, 2),
    }

    # Log layer information
    layer_info = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            layer_params = sum(p.numel() for p in module.parameters())
            if layer_params > 0:
                layer_info.append({
                    "name": name,
                    "type": module.__class__.__name__,
                    "parameters": layer_params,
                })

    model_info["layers"] = layer_info

    if results_path:
        path = os.path.join(results_path, "model_info.json")
        # Save model info
        with open(path, 'w') as f:
            json.dump(model_info, f, indent=2)

    # Log summary
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Model: {model_info['model_class']}")
        print(
            f"Total parameters: {model_info['parameters']['total']:,} ({model_info['parameters']['total_millions']}M)")
        print(
            f"Trainable parameters: {model_info['parameters']['trainable']:,} ({model_info['parameters']['trainable_millions']}M)")
        print(f"Model size: {model_info['memory']['total_mb']:.2f} MB")
        print(f"Number of layers: {len(layer_info)}")


def save_weights(
        store_path: str,
        model: nn.Module,
        device_ids: List[int],
        optimizer: torch.optim.Optimizer,
        epoch: int,
        all_time_all_metrics,
        all_losses,
        best_metric: float,
        args,
        scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None
) -> None:
    """
    Save a training checkpoint containing model weights, optimizer/scheduler states, and metadata.

    Behavior:
    - In Distributed Data Parallel (DDP), only rank 0 writes the file to avoid conflicts.
    - If `train_lora` is True, saves only LoRA adapter weights (`lora_state_dict`); otherwise saves the full model.
    - Uses `model.module.state_dict()` when the model is wrapped by DDP/DataParallel.
    - For an EMA `AveragedModel`, saves the weights of the model that it wraps.
    - Stores `epoch` and `best_metric` alongside optimizer/scheduler states.

    Args:
        all_losses:
        args:
        store_path: Destination file path for the checkpoint (will be overwritten).
        model: The model whose weights are being saved (may be wrapped by DDP/DataParallel).
        device_ids: List of GPU device IDs used during training (used to detect DP wrapping in non-DDP runs).
        optimizer: Optimizer whose state will be saved.
        epoch: Current training epoch to record in the checkpoint.
        all_time_all_metrics:
        best_metric: Best validation metric achieved so far.
        scheduler: Optional learning rate scheduler; its state is saved if provided.

    Returns:
        None
    """

    checkpoint: Dict[str, Any] = {
        "epoch": epoch,
        "optimizer_name": optimizer.__class__.__name__,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_metric": best_metric,
        "all_metrics": all_time_all_metrics,
        "all_losses": all_losses
    }

    # An EMA copy holds the plain model in .module, without DDP/DataParallel wrapper
    is_ema = isinstance(model, AveragedModel)
    if is_ema:
        model = model.module

    # Save model weights
    if args.train_lora_peft:
        model.save_pretrained(store_path + '_lora_')
    elif args.train_lora_loralib:
        import loralib as lora
        checkpoint["model_state_dict"] = lora.lora_state_dict(model)
    else:
        if is_ema:
            checkpoint["model_state_dict"] = model.state_dict()
        elif dist.is_initialized():
            # In DDP, use .module
            checkpoint["model_state_dict"] = model.module.state_dict()
        else:
            checkpoint["model_state_dict"] = (
                model.state_dict() if len(device_ids) <= 1 else model.module.state_dict()
            )

    # Save only on rank 0 (or if not using DDP)
    if not dist.is_initialized() or dist.get_rank() == 0:
        torch.save(checkpoint, store_path)


def save_last_weights(
        args: argparse.Namespace,
        model: nn.Module,
        device_ids: List[int],
        optimizer: torch.optim.Optimizer,
        epoch: int,
        all_time_all_metrics,
        all_losses,
        best_metric: float,
        scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None,
) -> None:
    """
    Save the latest training checkpoint for continuation or recovery.

    The checkpoint is always written to:
        {args.results_path}/last_{args.model_type}.ckpt

    This wraps `save_weights` and ensures the latest model/optimizer/scheduler
    states are recorded, along with the current epoch and best metric. In DDP,
    only rank 0 performs the save. Supports both standard and LoRA training.

    Args:
        all_time_all_metrics:
        args: Training arguments. Must define `results_path`, `model_type`,
              and `train_lora`.
        model: Model instance (may be wrapped by DDP/DataParallel).
        device_ids: List of GPU IDs used for training.
        optimizer: Optimizer whose state will be saved.
        epoch: Current training epoch.
        best_metric: Current best validation metric.
        scheduler: Optional learning rate scheduler to save state for.

    Returns:
        None
    """
    store_path = f"{args.results_path}/last_{args.model_type}.ckpt"
    save_weights(
        store_path=store_path,
        model=model,
        device_ids=device_ids,
        optimizer=optimizer,
        epoch=epoch,
        all_time_all_metrics=all_time_all_metrics,
        all_losses=all_losses,
        best_metric=best_metric,
        args=args,
        scheduler=scheduler
    )
