# DeFormer

`model_type`: `deformer`

DeFormer separates a stereo mixture into 12 instrument-family stems:

```
drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings
```

- **Paper:** Or Tal and Yossi Adi, "DeFormer: Latent-Based Music Source Separation Beyond Four Stems", ICLR 2027,
  [arXiv:2612.27220](https://arxiv.org/abs/2612.27220).
- **Code:** [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer).
- **Weights:** [facebook/DeFormer](https://huggingface.co/facebook/DeFormer).

## License: non-commercial

**Upstream code.** The model code in `models/deformer/`, except `lowmem.py`, is copied without changes from the
upstream repository (commit `5adac7a7b51d`). It is licensed under **CC-BY-NC 4.0**: it may not be used commercially. See
[models/deformer/NOTICE.md](../models/deformer/NOTICE.md) and
[models/deformer/LICENSE](../models/deformer/LICENSE).

**Released weights.** The released weights are also CC-BY-NC 4.0.

**Adapted file.** `models/deformer/lowmem.py` (low-memory inference) is adapted from the upstream code and is
CC-BY-NC 4.0 as well.

**Everything else is MIT.** The rest of this repository, including the MSST glue code for DeFormer, stays MIT.
That covers the model registration, the checkpoint loading, the configs and the tests. The package metadata
declares `MIT AND CC-BY-NC-4.0`.

## Architecture

```
mix [B, 2, L], L = 176400 (4 s)
 --STFT (n_fft 4096, hop 1024, rectangular window, normalized)--> [B, 4, F, T]
 --band-split down-sampling (low / mid / high bands, SCNet-style), 2 or 3 levels--> latent [B, C, Fr, T]
 --De-Mix: expand into 12 slot streams, axial joint attention (time, then frequency) across all slots--> 12 latents
 --one shared decoder (joint-attention fusion with the encoder skips + band-split up-sampling)
   with a per-slot readout--> 12 complex spectrograms --iSTFT--> stems [B, 12, 2, L]
```

**No masks.** The decoder predicts the stem spectrograms directly.

**Fixed 4 s window.** The attention blocks build their rotary position ids for one latent grid, so the model
only accepts `segment_samples` = 176400 samples. Other lengths are rejected with an `AssertionError`.

- **Long audio is fine.** MSST's `demix` pads every chunk to `audio.chunk_size`, so audio of any length works as
  long as `audio.chunk_size` equals `model.segment_samples`.
- **Overlap.** The configs use 50 % overlap (`num_overlap: 2`), as the upstream `Separator` does.

**Mixed precision.** On CUDA, the model runs everything between the STFT and the iSTFT in bf16 autocast by
itself.

## Released checkpoints and configs

| Checkpoint | Config | Parameters | MoisesDB cSDR, all / vocals* |
|---|---|---|---|
| `deformer_s.pt` | `configs/config_deformer_s.yaml` | 46.0M | 4.93 / 9.17 |
| `deformer_m.pt` | `configs/config_deformer_m.yaml` | 152.5M | 5.29 / 9.64 |
| `deformer_paper.pt` | `configs/config_deformer_paper.yaml` | 155.8M | 4.40 / 9.15 |
| `deformer_paper_adv.pt` | `configs/config_deformer_paper.yaml` | 155.8M | 4.62 / 9.18 |

\* Scores from the upstream README, measured with the upstream evaluation: cSDR, museval, median over
one-second chunks. They were not re-measured in MSST.

**Loading.** The release checkpoints (`{"format_version", "config", "model"}`) load directly with
`--start_check_point`. `utils.model_utils.unwrap_release_checkpoint` takes out the state dict.

```python
from huggingface_hub import hf_hub_download
hf_hub_download("facebook/DeFormer", "deformer_s.pt", local_dir="pretrained/DeFormer")
```

## MVSEP leaderboard results

SDR in dB on the [MVSEP quality checker](https://mvsep.com/quality_checker/multisong_leaderboard). The stems were
separated with MSST, using the released weights and the shipped configs (`num_overlap: 2`). The model blocks were
compiled with `torch.compile` for speed.

| Leaderboard | Stem | DeFormer-S | DeFormer-M |
|---|---|---:|---:|
| [Multisong](https://mvsep.com/quality_checker/multisong_leaderboard?algo_name_filter=deformer) | vocals | 9.67 | 10.25 |
| | instrum | 15.98 | 16.55 |
| | bass | 12.93 | 13.48 |
| | drums | 12.44 | 12.79 |
| | other | 7.27 | 7.75 |
| [MUSDB18 test](https://mvsep.com/quality_checker/leaderboard/musdb18/?sort=vocals&algo_name_filter=deformer) | vocals | 10.92 | — |
| | instrum | 17.33 | — |
| | bass | 9.19 | — |
| | drums | 11.59 | — |
| | other | 7.43 | — |
| [Guitar](https://mvsep.com/quality_checker/leaderboard/guitar/?sort=guitar&algo_name_filter=deformer) | guitar | 6.74 | 7.11 |
| | other | 13.71 | 14.08 |
| [Piano](https://mvsep.com/quality_checker/leaderboard/piano/?sort=piano&algo_name_filter=deformer) | piano | 5.37 | 5.83 |
| | other | 17.65 | 18.11 |
| [Strings](https://mvsep.com/quality_checker/leaderboard/strings/?sort=strings&algo_name_filter=deformer) | strings | 3.57 | 3.83 |
| | other | 14.53 | 14.78 |
| [Wind](https://mvsep.com/quality_checker/leaderboard/wind/?sort=wind&algo_name_filter=deformer) | wind | 6.32 | 6.69 |
| | other | 15.69 | 16.06 |

"—": not evaluated yet.

**How the stems were built:**

- `guitar` is `ac_guitar + e_guitar`. The other target stems are the model outputs.
- `instrum` is the mixture minus `vocals`.
- `other` is the mixture minus the target stems of that leaderboard.

## Inference

```bash
python inference.py --model_type deformer --config_path configs/config_deformer_s.yaml \
  --start_check_point pretrained/DeFormer/deformer_s.pt \
  --input_folder input --store_dir output
```

All 12 stems are written.

### Memory and speed

**Upstream needs a large GPU.** The upstream forward runs every De-Mix sequence and all 12 slots at once. For one
4 s window of DeFormer-S that is about 9 GB for the bottleneck and more than 16 GB for the decoder.

**Chunked inference.** MSST builds the model as `DeFormerLowMem` (`models/deformer/lowmem.py`). In eval mode it
runs the same computation in chunks:

- `attention_chunk_rows` is the number of sequences per De-Mix attention or MLP call.
- `slots_per_decode` is the number of slots per pass through the shared decoder.

The math is the same as in the upstream forward, and the CPU tests compare the two on a small model. With the
released S weights, `attention_chunk_rows` did not change the output, and `slots_per_decode` changed it by at most
2.3e-5 (bf16 rounding).

| DeFormer-S, one 4 s window, RTX A4000 | Peak memory | Time |
|---|---|---|
| Upstream forward | > 16 GiB | — |
| `slots_per_decode: 1`, `attention_chunk_rows: 0` | 8.9 GiB | 3.8 s |
| `slots_per_decode: 1`, `attention_chunk_rows: 32` (shipped configs) | 4.4 GiB | 3.9 s |

**A whole track.** `inference.py` separated a 30 s track in 68 s with at most 7.9 GB of GPU memory in use.

**Why it is slow.** In a profile of DeFormer-S, about half of the GPU time went to element-wise operations (RoPE,
fp32 normalisation, dtype casts) and about 18 % to attention. Upstream compiles the attention blocks with `torch.compile` during training.
`inference.batch_size: 1` is the default, because larger batches are not faster.

**Close to upstream stitching.** On a real track, the MSST output differed from upstream-style stitching
by 24–29 dB SDR on the audible stems. The upstream stitching uses a Hann window floored at 1e-2 with the last
window flush with the end. The two use different overlap windows, chunk positions and edge padding.

## Training and fine-tuning

`deformer` is trained with MSST's standard losses, chosen with `--loss`, for example
`--loss masked_loss multistft_loss`.

**Not ported.** The upstream training objective is not ported:

- a gradient balancer over per-slot L1 / mel / complex-STFT terms;
- an absent-slot leakage penalty, plus remix and latent-additivity heads;
- adversarial fine-tuning with a multi-scale STFT discriminator.

They depend on the upstream trainer (the balancer backpropagates through the model output itself), so results of
MSST training will not match the released checkpoints.

**Data.** `training.instruments` must list the model's `sources` in the same order. The training crop is the
fixed 4 s window (`audio.chunk_size: 176400`).

**Fine-tuning on fewer stems.** Set both `model.sources` and `training.instruments` to your stems, then start from
a release checkpoint with `--start_check_point`:

- **Shared weights load unchanged:** the encoder, the attention blocks and the decoder trunk.
- **Per-slot weights are cropped to the first stems:** the slot embeddings, the per-slot affine, the expand
  projection and the per-slot readouts. Order your `sources` to match the release order where you can.

**Memory: training needs a large GPU.** Training uses the upstream forward, so the chunked inference path does
not apply.

- **Measured.** DeFormer-S with full activation checkpointing ran out of memory at batch size 1 under a 12 GiB
  limit. Larger cards were not tested; the upstream configs note that they fit 80 GB GPUs.
- **Checkpointing settings.** `n_checkpointed` and `checkpoint_fusion` only trade compute for memory and do not
  change the weights. All three configs turn them on; for the paper model the authors used `0` / `false`.

## Config reference

`model:` holds the fields of `DeFormerConfig` plus the two MSST inference-memory options:

| Key | Meaning |
|---|---|
| `sources` | Output slots, in order. The release has 12. |
| `sample_rate`, `audio_channels` | 44100, 2. |
| `segment_samples` | The fixed input window (176400 = 4 s). It is part of the architecture. |
| `dims` | `[4, C1, ...]`: the STFT channels, then one width per down/up-sampling level. |
| `nfft`, `hop_size` | STFT size (4096 / 1024). |
| `band_ratios`, `band_strides`, `band_kernels` | Low / mid / high band split per level. |
| `band_depths`, `band_compress`, `conv_kernel` | Gated convolutions per band and their hidden width (`C / compress`). |
| `slot_width`, `n_demix_layers`, `mlp_ratio` | Width per slot, depth and MLP ratio of the De-Mix bottleneck. |
| `n_checkpointed`, `checkpoint_fusion` | Activation checkpointing; affects training memory only. |
| `slots_per_decode`, `attention_chunk_rows` | MSST-only inference-memory options; see [Memory and speed](#memory-and-speed). They do not change the output. |

## Files

| File | Contents | License |
|---|---|---|
| `models/deformer/*.py`, except `lowmem.py` | Upstream model code, unchanged. | CC-BY-NC 4.0 |
| `models/deformer/lowmem.py` | Low-memory inference (`DeFormerLowMem`, `build_deformer`), adapted from upstream. | CC-BY-NC 4.0 |
| `models/deformer/LICENSE`, `NOTICE.md` | Upstream license and the origin notice. | — |
| `configs/config_deformer_{s,m,paper}.yaml` | Configs matching the released checkpoints. | MIT |
| `utils/settings.py`, `utils/model_utils.py` | Model registration and release-checkpoint loading. | MIT |
| `tests/test_deformer.py` | CPU tests. | MIT |

The CPU tests check:

- the output shape and the fixed window;
- the shipped configs against the released parameter counts;
- loading the release checkpoint format for inference and training;
- partial loading with fewer stems;
- `demix` with the fixed window;
- that low-memory inference matches the upstream forward, and that training keeps the upstream forward.
