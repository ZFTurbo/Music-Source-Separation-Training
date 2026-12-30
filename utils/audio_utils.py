
import numpy as np
import os
import soundfile as sf
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional, Union

import torch
import torch.nn.functional as F
import torch.distributed as dist


def apply_mixture_consistency(
    waveforms: Dict[str, np.ndarray],
    mix: np.ndarray,
    device: Union[str, torch.device],
    method: str = 'stft',
    sample_rate: int = 44100,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> Dict[str, np.ndarray]:
    """
    Make the separated stems add up to the mixture by sharing the leftover signal.

    The leftover is `mix - sum(stems)`. It is split between the stems by the
    chosen rule, so the corrected stems add up to the mixture exactly.

    Parameters
    ----------
    waveforms : Dict[str, np.ndarray]
        Stems as dict name -> array of shape (channels, samples).
    mix : np.ndarray
        Mixture with shape (channels, samples).
    device : str or torch.device
        Device for the computation, e.g. 'cpu', 'cuda:0' or 'mps'.
    method : str
        Rule used to split the leftover: 'waveform' (smoothed power in the
        time domain) or 'stft' (per-band correlation in the STFT domain).
    sample_rate : int
        Sample rate used to smooth the stem power.
    n_fft, hop_length : int
        STFT settings.

    Returns
    -------
    Dict[str, np.ndarray]
        New dict with the corrected stems. The input arrays are not changed.
    """
    if method not in ('waveform', 'stft'):
        raise ValueError(f"Unknown mixture consistency method: {method}")

    names = list(waveforms.keys())
    if len(names) < 2:
        print('Mixture consistency needs at least 2 stems. Skipped.')
        return waveforms

    length = min([mix.shape[-1]] + [waveforms[name].shape[-1] for name in names])
    device = torch.device(device)

    if method == 'waveform':
        def run(dev):
            mix_t = torch.from_numpy(np.ascontiguousarray(mix[..., :length])).to(dev)
            stems_np = np.stack([waveforms[name][..., :length] for name in names]).astype(np.float32)
            stems_t = torch.from_numpy(np.ascontiguousarray(stems_np)).to(dev)

            with torch.no_grad():
                residual = mix_t - stems_t.sum(dim=0)

                power = (stems_t ** 2).mean(dim=1)
                window = max(1, min(int(0.5 * sample_rate), length))
                half = window // 2
                index = torch.arange(length, device=dev)
                lo = torch.clamp(index - half, min=0)
                hi = torch.clamp(index + half + 1, max=length)
                smoothed = []
                for p in power:
                    cumulative = torch.cat((
                        torch.zeros(1, dtype=torch.float64, device=dev),
                        torch.cumsum(p.to(torch.float64), dim=0),
                    ))
                    smoothed.append((cumulative[hi] - cumulative[lo]) / (hi - lo).to(torch.float64))
                power = torch.stack(smoothed)

                weights = power / (power.sum(dim=0, keepdim=True) + 1e-12)
                corrected = stems_t + weights[:, None, :] * residual[None, :, :]
                return corrected.detach().cpu().numpy()

        corrected = run(device)

        result = dict(waveforms)
        for i, name in enumerate(names):
            result[name] = corrected[i]
        return result

    kf, kt = 3, 5
    eps = 1e-8

    def run(dev):
        window = torch.hann_window(n_fft, device=dev, dtype=torch.float32)
        result = {name: waveforms[name].copy() for name in names}
        pad_mode = 'reflect' if length > n_fft // 2 else 'constant'

        def to_spec(audio):
            audio_t = torch.from_numpy(
                np.ascontiguousarray(audio[:length], dtype=np.float32)
            ).to(dev)
            return torch.stft(
                audio_t, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                window=window, center=True, pad_mode=pad_mode, return_complex=True,
            )

        def smooth_power(power):
            pooled = F.avg_pool2d(
                power.unsqueeze(0).unsqueeze(0), (kf, kt), stride=1,
                padding=(kf // 2, kt // 2), count_include_pad=False,
            )
            return pooled[..., :power.shape[-2], :power.shape[-1]].squeeze(0).squeeze(0)

        def match_score(residual, spec):
            return smooth_power((residual.conj() * spec).real.clamp_min(0.0))

        with torch.no_grad():
            for ch in range(mix.shape[0]):
                mix_spec = to_spec(mix[ch])
                stems_sum = torch.zeros_like(mix_spec)
                for name in names:
                    stems_sum = stems_sum + to_spec(waveforms[name][ch])

                residual = mix_spec - stems_sum

                score_sum = torch.zeros_like(mix_spec.real)
                for name in names:
                    score_sum = score_sum + match_score(residual, to_spec(waveforms[name][ch]))

                for name in names:
                    spec = to_spec(waveforms[name][ch])
                    score = match_score(residual, spec)
                    weights = torch.where(
                        score_sum > eps,
                        score / score_sum.clamp_min(eps),
                        torch.full_like(score, 1.0 / len(names)),
                    )
                    corrected = spec + weights * residual
                    audio = torch.istft(
                        corrected, n_fft=n_fft, hop_length=hop_length,
                        win_length=n_fft, window=window, center=True,
                        length=length, return_complex=False,
                    ).cpu().numpy()
                    result[name][ch, :length] = audio
        return result

    return run(device)


def read_audio_transposed(path: str, instr: Optional[str] = None, skip_err: bool = False) -> Tuple[Optional[np.ndarray], Optional[int]]:
    """
    Read an audio file and return transposed waveform data with channels first.

    Loads the audio file from `path`, converts mono signals to 2D format, and
    transposes the array so that its shape is (channels, length). In case of
    errors, either raises an exception or skips gracefully depending on
    `skip_err`.

    Args:
        path (str): Path to the audio file to load.
        instr (Optional[str], optional): Instrument name, used for informative
            messages when `skip_err` is True. Defaults to None.
        skip_err (bool, optional): If True, skip files with read errors and
            return `(None, None)` instead of raising. Defaults to False.

    Returns:
        Tuple[Optional[np.ndarray], Optional[int]]: A tuple containing:
            - NumPy array of shape (channels, length), or None if skipped.
            - Sampling rate as an integer, or None if skipped.
    """

    should_print = not dist.is_initialized() or dist.get_rank() == 0

    try:
        mix, sr = sf.read(path)
    except Exception as e:
        if skip_err:
            if should_print:
                print(f"No stem {instr}: skip!")
            return None, None
        else:
            raise RuntimeError(f"Error reading the file at {path}: {e}")
    else:
        if len(mix.shape) == 1:  # For mono audio
            mix = np.expand_dims(mix, axis=-1)
        return mix.T, sr


def mono_to_stereo(audio: np.ndarray, config) -> np.ndarray:
    """
    Duplicate the channel of a mono signal if the model works with stereo.

    The number of channels is `audio.num_channels` of the config, or `training.channels`
    if it is not set (Demucs-type configs).

    Args:
        audio (np.ndarray): Input audio array of shape (channels, time).
        config: Model config (ConfigDict or OmegaConf).

    Returns:
        np.ndarray: Array of shape (2, time) for a mono signal and a stereo model,
        otherwise the input array.
    """

    num_channels = config.get('audio', {}).get('num_channels', config.training.get('channels'))
    if audio.shape[0] == 1 and num_channels == 2:
        return np.concatenate([audio, audio], axis=0)
    return audio


def normalize_audio(audio: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Normalize an audio signal using mean and standard deviation.

    Computes the mean and standard deviation from the mono mix of the input
    signal, then applies normalization to each channel.

    Args:
        audio (np.ndarray): Input audio array of shape (channels, time) or (time,).

    Returns:
        Tuple[np.ndarray, Dict[str, float]]: A tuple containing:
            - Normalized audio with the same shape as the input.
            - A dictionary with keys "mean" and "std" from the original audio.
    """

    mono = audio.mean(0)
    mean, std = mono.mean(), mono.std()
    return (audio - mean) / std, {"mean": mean, "std": std}


def denormalize_audio(audio: np.ndarray, norm_params: Dict[str, float]) -> np.ndarray:
    """
    Reverse normalization on an audio signal.

    Applies the stored mean and standard deviation to restore the original
    scale of a previously normalized signal.

    Args:
        audio (np.ndarray): Normalized audio array to be denormalized.
        norm_params (Dict[str, float]): Dictionary containing the keys
            "mean" and "std" used during normalization.

    Returns:
        np.ndarray: Denormalized audio with the same shape as the input.
    """

    return audio * norm_params["std"] + norm_params["mean"]


def silence_inaudible_parts(
    stem: np.ndarray,
    mix: np.ndarray,
    sample_rate: int,
    threshold: float,
    min_duration: float = 3.0
) -> np.ndarray:
    """
    Silence the parts of a separated stem that can't be heard in the mixture.

    Where an instrument doesn't play, a model often leaves a faint rest of the
    other ones. The level is compared with the mixture at the same moment, so a
    quiet solo is kept. Everything else is returned unchanged.

    Args:
        stem (np.ndarray): Separated audio of shape (channels, time).
        mix (np.ndarray): Mixture of shape (channels, time).
        sample_rate (int): Sample rate of both.
        threshold (float): How many dB below the mixture the stem has to be.
        min_duration (float): Shortest part to silence, in seconds, so that the
            end of a note is not cut between two others.

    Returns:
        np.ndarray: Audio of shape (channels, time), with fades of a tenth of a second.
    """

    block = sample_rate // 10
    starts = np.arange(0, stem.shape[-1], block)

    def energy(audio):
        return np.add.reduceat(np.square(audio).mean(axis=0), starts)

    audible = energy(stem) * 10 ** (threshold / 10) >= energy(mix)
    # one more block on both sides, so that the fades are outside of what can be heard
    around = np.pad(audible, 1)
    audible = around[:-2] | around[1:-1] | around[2:]
    edges = np.flatnonzero(np.diff(np.concatenate([[True], audible, [True]])))
    for start, end in edges.reshape(-1, 2):
        if (end - start) * block < min_duration * sample_rate:
            audible[start:end] = True
    if audible.all():
        return stem

    gain = np.interp(np.arange(stem.shape[-1]), starts + block / 2, audible.astype(np.float32))
    return stem * gain.astype(stem.dtype)


def draw_spectrogram(waveform: np.ndarray, sample_rate: int, length: float, output_file: str) -> None:
    """
    Generate and save a spectrogram image from an audio waveform.

    Converts the provided waveform into a mono signal, computes its Short-Time
    Fourier Transform (STFT), converts the amplitude spectrogram to dB scale,
    and plots it using a plasma colormap.

    Args:
        waveform (np.ndarray): Input audio waveform array of shape (time, channels)
            or (time,).
        sample_rate (int): Sampling rate of the waveform in Hz.
        length (float): Duration (in seconds) of the waveform to include in the
            spectrogram.
        output_file (str): Path to save the resulting spectrogram image.

    Returns:
        None
    """

    import librosa.display

    # Cut only required part of spectorgram
    x = waveform[:int(length * sample_rate), :]
    X = librosa.stft(x.mean(axis=-1))  # perform short-term fourier transform on mono signal
    Xdb = librosa.amplitude_to_db(np.abs(X), ref=np.max)  # convert an amplitude spectrogram to dB-scaled spectrogram.
    fig, ax = plt.subplots()
    # plt.figure(figsize=(30, 10))  # initialize the fig size
    img = librosa.display.specshow(
        Xdb,
        cmap='plasma',
        sr=sample_rate,
        x_axis='time',
        y_axis='linear',
        ax=ax
    )
    ax.set(title='File: ' + os.path.basename(output_file))
    fig.colorbar(img, ax=ax, format="%+2.f dB")
    if output_file is not None:
        plt.savefig(output_file)


def draw_2_mel_spectrogram(
    estimates_waveform: np.ndarray,
    track_waveform: np.ndarray,
    sample_rate: int,
    length: float,
    output_base: str
) -> None:
    """
    Generate and save separate images for spectrograms and waveforms
    for both estimated and original audio.

    Creates two separate images:
    - One with mel-spectrograms (estimated vs original)
    - One with waveforms (estimated vs original)

    Args:
        estimates_waveform (np.ndarray): Estimated audio waveform
        track_waveform (np.ndarray): Original audio waveform
        sample_rate (int): Sampling rate in Hz
        length (float): Duration in seconds to include
        output_base (str): Base path for output files (without extension)

    Returns:
        None
    """
    import librosa.display

    # Prepare both waveforms
    waveforms = [estimates_waveform, track_waveform]
    titles = ["Estimated", "Original"]

    # Store processed (mono, possibly decimated) waveforms
    processed_waveforms: list[tuple[np.ndarray, int]] = []

    for waveform in waveforms:
        # Convert to mono if multi-channel
        mono_signal = waveform.mean(axis=-1) if len(waveform.shape) > 1 else waveform

        # Apply decimation for long audio signals
        if len(mono_signal) > 60 * sample_rate:
            # Decimation: take every second sample
            mono_signal = mono_signal[::2]
            effective_sr = sample_rate // 2
        else:
            effective_sr = sample_rate

        processed_waveforms.append((mono_signal, effective_sr))

    # Create mel-spectrograms figure
    fig_spec, axes_spec = plt.subplots(2, 1, figsize=(16, 10))

    for i, ((mono_signal, effective_sr), title) in enumerate(
        zip(processed_waveforms, titles)
    ):
        # Compute mel-spectrogram with reduced number of mel bins
        S = librosa.feature.melspectrogram(
            y=mono_signal,
            sr=effective_sr,
            n_mels=128
        )
        S_db = librosa.power_to_db(S, ref=np.max)

        # Plot mel-spectrogram
        img = librosa.display.specshow(
            S_db,
            cmap="plasma",
            sr=effective_sr,
            x_axis="time",
            y_axis="mel",
            ax=axes_spec[i]
        )
        axes_spec[i].set_title(
            f"Mel-spectrogram: {title}",
            fontsize=14,
            fontweight="bold"
        )
        axes_spec[i].set_xlabel("Time (seconds)", fontsize=12)
        axes_spec[i].set_ylabel("Frequency (Mel)", fontsize=12)

        # Colorbar intentionally disabled
        # fig_spec.colorbar(img, ax=axes_spec, format="%+2.f dB",
        #                   shrink=0.8, pad=0.02, location="right")

    # Set global title for spectrograms
    fig_spec.suptitle(
        f"Mel-spectrograms: {os.path.basename(output_base)}",
        fontsize=16,
        fontweight="bold",
        y=0.98
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.94, hspace=0.4, right=0.88)

    # Save spectrograms image with reduced DPI
    spec_output = f"{output_base}_spectrograms.jpg"
    plt.savefig(spec_output, dpi=150, bbox_inches="tight")
    plt.close(fig_spec)

    # Create waveforms figure
    fig_wave, axes_wave = plt.subplots(2, 1, figsize=(16, 8))

    for i, ((mono_signal, effective_sr), title) in enumerate(
        zip(processed_waveforms, titles)
    ):
        # Generate time axis
        time = np.linspace(
            0,
            len(mono_signal) / effective_sr,
            len(mono_signal)
        )

        # Plot simplified waveform for very long signals
        if len(mono_signal) > 100000:
            # Take every 10th sample for plotting
            plot_indices = np.arange(0, len(mono_signal), 10)
            axes_wave[i].plot(
                time[plot_indices],
                mono_signal[plot_indices],
                color="#00ff88",
                alpha=0.9,
                linewidth=0.5
            )
        else:
            axes_wave[i].plot(
                time,
                mono_signal,
                color="#00ff88",
                alpha=0.9,
                linewidth=0.8
            )

        axes_wave[i].fill_between(
            time,
            mono_signal,
            alpha=0.3,
            color="#00ff8833"
        )
        axes_wave[i].set_xlabel("Time (seconds)", fontsize=12)
        axes_wave[i].set_ylabel("Amplitude", fontsize=12)
        axes_wave[i].set_title(
            f"Waveform: {title}",
            fontsize=14,
            fontweight="bold"
        )
        axes_wave[i].grid(True, alpha=0.3, color="gray")
        axes_wave[i].set_xlim(0, time[-1])

    # Set global title for waveforms
    fig_wave.suptitle(
        f"Waveforms: {os.path.basename(output_base)}",
        fontsize=16,
        fontweight="bold",
        y=0.98
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.94, hspace=0.4)

    # Save waveforms image
    wave_output = f"{output_base}_waveforms.jpg"
    plt.savefig(wave_output, dpi=150, bbox_inches="tight")
    plt.close(fig_wave)

def draw_mel_spectrogram(waveform: np.ndarray, sample_rate: int, length: float, output_file: str) -> None:
    """
    Generate and save a spectrogram image from an audio waveform.

    Converts the provided waveform into a mono signal, computes its Short-Time
    Fourier Transform (STFT), converts the amplitude spectrogram to dB scale,
    and plots it using a plasma colormap.

    Args:
        waveform (np.ndarray): Input audio waveform array of shape (time, channels)
            or (time,).
        sample_rate (int): Sampling rate of the waveform in Hz.
        length (float): Duration (in seconds) of the waveform to include in the
            spectrogram.
        output_file (str): Path to save the resulting spectrogram image.

    Returns:
        None
    """

    import librosa.display

    # Cut only required part of spectrogram
    x = waveform

    # Compute mel-spectrogram instead of STFT
    S = librosa.feature.melspectrogram(
        y=x.mean(axis=-1),  # mono signal
        sr=sample_rate
    )

    # Convert to dB scale
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots()
    try:
        img = librosa.display.specshow(
            S_db,
            cmap='plasma',
            sr=sample_rate,
            x_axis='time',
            y_axis='mel',
            ax=ax
        )
        ax.set(title='Mel-spectrogram: ' + os.path.basename(output_file))
        fig.colorbar(img, ax=ax, format="%+2.f dB")
        if output_file is not None:
            plt.savefig(output_file)
    finally:
        plt.close(fig)

    plot_waveform_basic(waveform, sample_rate, output_file.replace('.jpg', '_waveform.jpg'))


def plot_waveform_basic(waveform, samplerate, output_path=None,  theme='dark'):
    data = waveform
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)
    try:

        themes = {
            'dark': {'bg': '#0f0f0f', 'wave': '#00ff88', 'fill': '#00ff8833'},
            'light': {'bg': 'white', 'wave': '#2563eb', 'fill': '#3b82f633'},
            'purple': {'bg': '#1a1a2e', 'wave': '#e94560', 'fill': '#e9456033'}
        }

        colors = themes.get(theme, themes['dark'])

        fig, ax = plt.subplots(figsize=(12, 3), facecolor=colors['bg'])

        time = np.linspace(0, len(data) / samplerate, len(data))

        ax.plot(time, data, color=colors['wave'], alpha=0.9, linewidth=0.8)
        ax.fill_between(time, data, alpha=0.3, color=colors['fill'])

        ax.set_facecolor(colors['bg'])
        if theme == 'dark' or theme == 'purple':
            ax.tick_params(colors='white', labelsize=8)
            ax.set_xlabel('Time (seconds)', color='white', fontsize=10)
            ax.set_ylabel('Amplitude', color='white', fontsize=10)
        else:
            ax.tick_params(colors='black', labelsize=8)

        ax.grid(True, alpha=0.2, color='gray')
        ax.set_xlim(0, time[-1])

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=200, bbox_inches='tight',
                        facecolor=colors['bg'], edgecolor='none')

    finally:
        plt.close()
