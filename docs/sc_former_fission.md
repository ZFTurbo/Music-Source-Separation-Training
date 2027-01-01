# SC-Former Fission

`model_type`: `sc_former_fission`

SC-Former (`sc_former`) with the conditioning from Stem Fission ([arXiv 2612.27694](https://arxiv.org/abs/2612.27694)):

- **Frozen encoder.** A frozen PupuM2D-Huge encoder computes features from the mixture.
- **Adapters.** Zero-initialised gated adapters inject those features into the separation net.
- **MIMO.** Optional multi-pass refinement.

**Not from the paper.** The paper uses a Mel-Band RoFormer with an SFC front end; here the backbone is SC-Former,
and only the conditioning is taken from Stem Fission. The paper's results do not apply to this model, and no
trained weights are provided.

For the encoder, the adapters and the weights setup, see [Stem Fission (unofficial)](stem_fission_unofficial.md).

## Why

**Fine-tune an existing model.** All new parameters start at zero, so the model is exactly a plain SC-Former at
initialisation:

- **No new inputs.** The model takes the same mixture as `sc_former`; the features are computed inside.
- **Checkpoints transfer.** A trained `sc_former` checkpoint loads unchanged, with only the adapter keys missing,
  and gives the same output.
- **Faster than training from scratch.** Starting from that checkpoint, you fine-tune the model with
  conditioning instead of training Stem Fission from scratch.

**Cost.**

- **Inference:** the encoder roughly doubles SC-Former's inference time.
- **Training memory:** a few GiB, see [Memory and speed](#memory-and-speed).

## Architecture

```
mixture (B, 2, N) 44.1 kHz
 |-- STFT (n_fft 4096, hop 1024 -> 43 Hz, 348 frames per 8 s) --> first_conv --> SD encoder
 |     --> separation net (6 dual-path layers on (B, 128, 90, 348)) --> one decoder per source --> masks
 |-- frozen PupuM2D-Huge --> 33 hidden states, 8 bands x 128 ch, 25 Hz -> STFT frames, LayerNorm
 '-- 7 gated adapters: before each dual-path layer and after the net,
     each output broadcast to all 90 frequency positions
```

### Where the adapters inject

SC-Former's separation net alternates two domains:

- **Even layers (0, 2, 4)** work on frames: 128 channels × 348 frames.
- **Odd layers (1, 3, 5)** work on the RFFT over time (`FeatureConversion`): 256 channels × 175 bins.
  The data in these layers is in that transformed domain, not on frames, so time-aligned features cannot be
  added directly.

**How odd layers get the features.** Before an odd layer, the adapter output goes through the same RFFT, real
and imaginary parts concatenated. The RFFT is linear, so this is the same as adding the features on frames
just before the conversion. `num_dplayer` must stay even, as in `sc_former`.

### Encoder features

The hidden states are processed as in the authors' [released code](stem_fission.md): the last state goes through the
final LayerNorm of the encoder, and every state is layer-normalized after the interpolation to STFT frames. The encoder is
the same too: the released v1-Large encoder file holds the same weights as the `student` branch of PupuM2D-Huge.

[`stem_fission_unofficial`](stem_fission_unofficial.md) differs here: it has no final LayerNorm, and it normalizes the
states before the interpolation.

### Frame alignment

**Frame times.** SC-Former left-pads the signal by `nfft - hop` and uses `center=False`, so STFT frame `j` is
centred at `((j + 1) * hop - nfft / 2) / sr` seconds. That is frame `j - 1` in hop units for the default
4096/1024. The PupuM2D states are interpolated to these exact times; `align_to_frames(..., t_out0=...)` does it.

**Adapters.** Adapters are the same as in Stem Fission (`CondAdapter`):

- **Layer mixing:** a per-channel softmax over the 33 layers.
- **MLP:** Linear → depthwise conv (kernel 3) → SiLU → Linear.
- **Output gate:** `tanh(gate)`, with the gate initialised at zero.

**Adapter size.** The default hidden size is 256: the model is 128 wide, against 512 in Stem Fission. That
gives 7 × 0.33M = 2.3M adapter parameters on top of SC-Former's 12.5M (vocals).

### MIMO refinement

Set `num_passes: 3` and `pass_loss_weights: [1, 2, 3]`. The model then refines its own estimates, as in
[Iterative Audio Separation with Mixture Consistency via MIMO Model Extension](https://arxiv.org/abs/2609.07226)
([code](https://github.com/SonyResearch/mimo-audio-separation)):

- **Input.** Every pass gets estimates of all K sources instead of the mixture. The first pass gets mixture / K for each.
- **Residual source.** A model with one source gets the rest of the mixture as the second one, K = 2. Only the sources of
  the config are returned. For several sources that do not cover the mixture, set `residual_source: true`.
- **Masks.** There are K × K complex masks: every new estimate is a masked sum of all the previous ones.
- **Mixture consistency.** After every pass, `(mixture - sum of estimates) / K` is added to each estimate.
- **Gradient.** With `detach_passes: true`, a pass gets no gradient from the later ones. Neither paper mentions this, but
  the code of the MIMO authors does it. `false` lets the gradient through all passes.
- **Pass embedding.** A learned vector per pass is added after the input layer. Passes beyond the trained ones reuse the last.

**Upgrading.** The input layer and the last decoder layer are extended by parallel zero-initialised layers (0.09M
parameters for vocals). A single-pass checkpoint loads into a multi-pass model, and with a residual source the output is
unchanged. Without one (several sources that cover the mixture), the projection changes it from the start.

**Cost.** The whole network, from the encoder to the decoders, runs once per pass. The PupuM2D features are computed once.

**Not taken from the MIMO paper:** the discriminator and the peak normalisation of the input.

### Loss

Same as `sc_former`: waveform L1 plus multi-resolution complex STFT L1. With MIMO, the per-pass losses are
weighted by `pass_loss_weights`.

## Files

| File | Contents |
|---|---|
| `models/sc_former_fission/sc_former_fission.py` | `SCFormerFission`, a subclass of `SCFormer`. |
| `models/stem_fission_unofficial/pupum2d_features.py` | The frozen PupuM2D feature extractor, shared with `stem_fission_unofficial`. |
| `models/stem_fission_unofficial/stem_fission_unofficial.py` | `CondAdapter`, shared with `stem_fission_unofficial`. |
| `configs/config_vocals_sc_former_fission.yaml` | Vocals config with the same SC-Former layout as `config_musdb18_sc_former.yaml`. |
| `tests/test_sc_former_fission.py` | CPU tests with a tiny random encoder. |

## Setup

**Dependencies.** Install the `sc_former_fission` extra. Its dependencies are the same as `stem_fission_unofficial`'s, and
it needs `timm>=1.0`.

**Encoder weights.** Download the PupuM2D weights into `pretrained/PupuM2D` as described in
[Stem Fission → PupuM2D weights](stem_fission_unofficial.md#pupum2d-weights).

## Training

**Fine-tune a trained `sc_former` vocals model (recommended).** Its `model:` section must match the
SC-Former part of the config: `dims`, `nfft`, `hop_size`, the `band_*` settings, `num_dplayer` and so on.

```bash
python train.py --model_type sc_former_fission \
  --config_path configs/config_vocals_sc_former_fission.yaml \
  --start_check_point results/sc_former_vocals.ckpt \
  --results_path results/sc_former_fission \
  --data_path datasets/train --valid_path datasets/valid --dataset_type 1 \
  --device_ids 0 --metrics sdr
```

The adapter weights are reported as "Not found in checkpoint, left as initialized"; this is expected.

**Start from scratch.** Run the same command without `--start_check_point`.

**`train_accelerate.py`.** It now uses `INTERNAL_LOSS_MODELS`, so both `sc_former_fission` and `stem_fission_unofficial`
work with it.

## Inference

```bash
python inference.py --model_type sc_former_fission \
  --config_path configs/config_vocals_sc_former_fission.yaml \
  --start_check_point results/sc_former_fission/model.ckpt \
  --input_folder input --store_dir output
```

The PupuM2D checkpoint is needed at inference too.

## Config reference

**SC-Former settings.** These are the same as `sc_former`. Note `use_torch_checkpoint`: in this model it also
covers the SD encoder and the decoders.

**New settings:**

| Key | Default | Meaning |
|---|---|---|
| `sample_rate` | 44100 | Input sample rate, used for the encoder resampling and the frame times. |
| `use_conditioning` | true | Run the encoder and the adapters. With `false`, the model is a plain SC-Former. |
| `pupum2d_checkpoint` | null | PupuM2D folder or `.safetensors` file. With `null`, a random encoder is used (tests only). |
| `pupum2d_branch` | student | Which encoder branch of the checkpoint to use. |
| `pupum2d_weights_dtype` | bfloat16 | Encoder weights dtype on CUDA. |
| `pupum2d_device` | null | Run the encoder on another device, for example `cuda:1`. |
| `cond_pool_channels` | 128 | Channels per frequency patch after pooling: 8 × 128 = 1024 per state. |
| `adapter_hidden` | 256 | Adapter hidden size. |
| `adapter_kernel` | 3 | Depthwise convolution kernel of the adapters. |
| `num_passes` | 1 | MIMO passes during training. |
| `inference_passes` | null | Passes at inference; `null` means `num_passes`. |
| `pass_loss_weights` | 1..num_passes | Loss weight of each pass. |
| `detach_passes` | true | No gradient between MIMO passes. |
| `residual_source` | null | Use the rest of the mixture as one more MIMO source. `null`: only if the model has one source. |

## Memory and speed

Measured on an RTX A4000 (16 GB): 8 s crops, bf16 autocast, `use_torch_checkpoint: true`, vocals, peak
allocated memory.

| Setup | Peak memory | Time per step |
|---|---|---|
| `sc_former` (reference), batch 2 | 5.3 GiB | 0.79 s |
| 1 pass, batch 2 | 4.4 GiB | 1.08 s |
| 1 pass, batch 4 | 7.6 GiB | 2.12 s |
| 3 passes, batch 1 | 5.2 GiB | 1.66 s |
| 3 passes, batch 2 | 8.4 GiB | 3.19 s |

**Without checkpointing.** Even plain `sc_former` needs more than 12 GiB at batch 2. Keep
`use_torch_checkpoint: true` on 16 GB cards.

**Inference.** For one 8 s chunk in fp32, `sc_former` takes 205 ms and `sc_former_fission` takes 331 ms, or
864 ms with 3 passes. Computing the PupuM2D features alone takes about 110 ms in bf16.

## Verification

- **CPU tests.** `tests/test_sc_former_fission.py` checks that:
  - an `sc_former` state dict loads with only the adapter keys missing, and the output and loss equal
    `sc_former`'s;
  - the encoder is not in the `state_dict`;
  - injecting before odd layers equals injecting before the RFFT;
  - a 1-pass checkpoint loads into the 3-pass model unchanged;
  - the MIMO estimates add up to the mixture, and `detach_passes` stops the gradient between passes;
  - a training step gives gradients for all gates;
  - frame times are aligned correctly;
  - the features equal those of the released encoder code for the same weights;
  - `get_model_from_config` builds the model;
  - the shipped config matches the `sc_former` layout.
- **Real weights.** With the PupuM2D-Huge weights on real music:
  - an `sc_former` checkpoint, loaded the way `train.py` does it, gives exactly the same output (max
    difference 0);
  - `train.py` from that checkpoint ran 20 steps for 1 and 3 passes;
  - after these steps the gates had opened, and the conditioning changed the output;
  - `inference.py` ran on the resulting checkpoint.
