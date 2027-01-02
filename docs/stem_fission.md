# Stem Fission

`model_type`: `stem_fission`

The official networks and weights of **Stem Fission: Source Separation Using Pre-learned Embeddings**
(R. Dunn, L. Polisi, Z. Qian, J. Cheng, G.-P. Yang, Meta, 2026): [paper](https://arxiv.org/abs/2612.27694),
[code](https://github.com/facebookresearch/stem-fission), [weights](https://huggingface.co/facebook/stem-fission).
Code and weights are under the MIT license, see [`models/stem_fission/NOTICE.md`](../models/stem_fission/NOTICE.md).

The re-implementation that was written from the paper is a separate model,
[`stem_fission_unofficial`](stem_fission_unofficial.md). Weights of one do not load into the other.

## Models

| Model | Stems | Config | Files from Hugging Face |
|---|---|---|---|
| v1-Large | vocals, drums, bass, other | `configs/config_musdb18_stem_fission_v1_large.yaml` | encoder (3.4 GB), vocals, drums, bass (0.26 GB each) |
| v1-Large | vocals | `configs/config_vocals_stem_fission_v1_large.yaml` | encoder, vocals |
| v1-Small | vocals, drums, bass, other | `configs/config_musdb18_stem_fission_v1_small.yaml` | encoder (1.6 GB), separator (0.16 GB) |
| dereverb-v1-Large | vocals (dry), reverb | `configs/config_dereverb_stem_fission_v1_large.yaml` | its own encoder (3.4 GB), separator (0.28 GB) |

- **v1-Large** has one separator per stem, and each refines its estimate in 3 passes. `other` is the mixture minus
  the three stems. One stem takes a third of the time of four.
- **v1-Small** has one separator for all stems and a single pass.
- **dereverb-v1-Large** removes the reverb from isolated vocals, such as the vocals of the other models. It is not made
  for full mixes or other instruments. It has one separator and a single pass. `reverb` is the input minus the dry vocals.

## Setup

No extra dependencies are needed. Download the weights to `pretrained/stem_fission`, where the configs look for them:

```python
from huggingface_hub import snapshot_download

snapshot_download("facebook/stem-fission", allow_patterns="stem-fission-v1-Large-*.pt",  # or v1-Small, dereverb-v1-Large
                  local_dir="pretrained/stem_fission")
```

The paths are in the `model` section of the config. A relative path is looked up in the current directory, then in the
root of the repository.

## Inference

```bash
python inference.py --model_type stem_fission \
  --config_path configs/config_musdb18_stem_fission_v1_large.yaml \
  --input_folder input --store_dir output --half
```

- `--start_check_point` is not needed: the config names the released weights.
- `--half` runs the separators in pure bf16, like the official code. Without it they run in fp32 with bf16 autocast,
  which gives the same quality but is slower and takes more memory.
- `--compile` compiles the attention blocks and works together with `--half`.

Time of one stem of v1-Large for one 8 s chunk (3 passes) on an RTX A4000: 3.5 s with `--half`, the same as the official
code, and 2.8 s with `--half --compile`. The peak memory is about 5 GB.

The quality settings of the official code are two numbers in the config:

| Official quality | `model.inference_passes` (v1-Large only) | `inference.num_overlap` |
|---|---:|---:|
| `medium` (default of v1-Small) | 1 | 2 |
| `high` | 3 | 2 |
| `highest` (default of v1-Large and dereverb-v1-Large) | 3 | 4 |

Keep the chunk size of 8 s (352800 samples), the released models were made for it.

### Difference from the official code

The networks give the same output: on a 1.5 s excerpt in fp32 on CPU, the four stems of v1-Large differ from the official
code by at most 1.4e-6. On a GPU in bf16, the stems match the official output at about 40-60 dB (rounding noise).

The chunks are cut and crossfaded in the same way, but the official code encodes an incomplete last chunk without padding,
and MSST with it. Only the end of a song differs: the last 2 s with `num_overlap: 4`, the last 4 s with 2. More of it
differs in excerpts that are too short for MSST to extend their edges (up to 12 s with `num_overlap: 4`).

For `dereverb-v1-Large` the official code does not extend the song by reflection, and its last chunk is moved back to end
with the song. `inference.extend_edges: false` in the config does the same, so the chunks are identical. Only songs
shorter than 8 s differ: MSST encodes them with zero padding, the official code without it.

## MVSEP leaderboard results

SDR in dB on the [MVSEP quality checker](https://mvsep.com/quality_checker/multisong_leaderboard) for v1-Large with the
quality `highest`. The stems were separated with the official code.

| Leaderboard | vocals | instrum | bass | drums | other |
|---|---:|---:|---:|---:|---:|
| [Multisong](https://mvsep.com/quality_checker/entry/11614) | 13.18 | 19.49 | 17.13 | 16.02 | 9.40 |
| [MUSDB18 test](https://mvsep.com/quality_checker/entry/11631) | 15.11 | 21.52 | 13.55 | 15.50 | 10.25 |

`instrum` is the mixture minus `vocals`.

## Fine-tuning

```bash
python train.py --model_type stem_fission \
  --config_path configs/config_vocals_stem_fission_v1_large.yaml \
  --results_path results/stem_fission_vocals \
  --data_path <train_folder> --valid_path <valid_folder> \
  --dataset_type 1 --device_ids 0 --metrics sdr
```

Training starts from the released separators that the config names. For drums or bass, change `model.stems`,
`training.instruments` and `training.target_instrument`.

**What is trained.** Only the separators. The encoder is frozen, stays in bf16 and is not saved: a checkpoint holds the
separators alone. To use it, pass it as `--start_check_point`, it replaces the released separators. The encoder file is
still needed.

**Loss.** The authors did not release training code. The loss here is the one of the MSST RoFormers, a waveform L1 and a
multi-resolution STFT L1. For v1-Large it is summed over the 3 passes with weights 1 : 2 : 3. The learning rate and the
other training settings in the configs are starting points, not values from the paper.

**Memory.** `use_torch_checkpoint: true` recomputes the activations in the backward pass, and `checkpoint_chunks` is the
number of parts that the attention blocks are split into for that. More parts need less memory and give the same result.
Measured on an RTX A4000 (16 GB) with batch size 1, 8 s chunks and `checkpoint_chunks: 8`, without the EMA copy:

| Model | Passes | Peak memory | Time per step |
|---|---:|---:|---:|
| v1-Large, vocals | 3 | 9.5 GB | 27 s |
| v1-Large, vocals | 1 | 9.3 GB | 10 s |
| v1-Small, 4 stems | 1 | 4.5 GB | 2.4 s |

It is better to fine-tune the stems of v1-Large one at a time: three separators at once take three times longer, and
11.8 GB already with 1 pass.
If memory is still short, reduce `audio.chunk_size` and set `inference.chunk_size: 352800` to keep 8 s in validation.

**Training from scratch** is not supported: the released code does not say how the weights were initialised. Use
[`stem_fission_unofficial`](stem_fission_unofficial.md) for that.

## Config reference

| Key (`model`) | Meaning |
|---|---|
| `stems` | Stems to return, same as `training.instruments`, or only `training.target_instrument`. |
| `separators` | Released separators: the `stems` that each returns, in its own order, and its `checkpoint`. Those that `stems` don't need are not loaded. |
| `residual` | Stem computed as the mixture minus the others. |
| `encoder_checkpoint`, `encoder_dim`, `encoder_depth` | The frozen encoder. |
| `encoder_loudest_channel` | The encoder gets the louder channel instead of the mean of both (dereverb-v1-Large). |
| `dim`, `heads`, `bands`, `spectral_dim`, `spectral_heads`, `strides`, `conv_kernel`, `value_gain`, `band_bias` | Size of the separators. They belong to the weights. |
| `refinement_passes` | Passes that the separators were trained with, 0 for v1-Small and dereverb-v1-Large. |
| `inference_passes`, `pass_loss_weights` | Passes in inference, and the weight of every pass in the loss. |
| `multi_stft_*` | The STFT part of the loss. |
| `use_torch_checkpoint`, `checkpoint_chunks` | Memory in training. |
