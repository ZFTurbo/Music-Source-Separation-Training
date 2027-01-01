# Stem Fission (unofficial)

`model_type`: `stem_fission_unofficial`

Unofficial re-implementation of **Stem Fission: Source Separation Using Pre-learned Embeddings**
(R. Dunn, L. Polisi, Z. Qian, J. Cheng, G.-P. Yang, Meta, 2026) — [arXiv:2612.27694](https://arxiv.org/abs/2612.27694).

This implementation follows the paper text and was written before the authors released their
[code](https://github.com/facebookresearch/stem-fission) and [weights](https://huggingface.co/facebook/stem-fission).
The architecture differs in details, so the official weights do not load into this model. To use them, see
[Stem Fission](stem_fission.md).
Where the paper does not specify a detail, the choice made here is marked `ASSUMPTION` in the
source and listed in [Implementation choices](#implementation-choices-not-specified-in-the-paper).

## Contents

- [Idea](#idea)
- [Results reported in the paper](#results-reported-in-the-paper)
- [Architecture](#architecture)
- [Files](#files)
- [Setup](#setup)
- [Training](#training)
- [Inference](#inference)
- [Config reference](#config-reference)
- [Memory and speed](#memory-and-speed)
- [Implementation choices not specified in the paper](#implementation-choices-not-specified-in-the-paper)
- [Known issues and notes](#known-issues-and-notes)
- [Verification](#verification)
- [References](#references)

## Idea

Music source separation is usually trained only on mixtures with isolated stems, and such data is scarce.
Stem Fission conditions a strong supervised separator on features from a **frozen self-supervised
music encoder**, [PupuM2D](https://github.com/sizigi/PupuM2D), pre-trained on ~100k hours of unlabeled music.

- The encoder keeps 8 frequency bands per frame, so its features carry time-frequency structure.
- They are injected into the separator through zero-initialised gated adapters. Training therefore starts
  exactly from the unconditioned separator and learns how much of the encoder to use.

## Results reported in the paper

MUSDB18-HQ test set (out-of-domain; trained on a private ~17k-song dataset), museval cSDR, dB:

| Protocol | Vocals | Drums | Bass | Other | Avg |
|---|---:|---:|---:|---:|---:|
| each stem alone | 15.30 | 16.84 | 15.68 | 12.05 | 14.97 |
| all four jointly | 14.55 | 16.83 | 15.25 | 11.27 | 14.48 |

For comparison, the paper lists BS-RoFormer (L=12) at 11.99 dB and Logic Pro 13.0.1 at 12.14 dB average.

Key ablations from the paper (single seed unless noted):

| Component | Gain |
|---|---|
| PupuM2D-Huge conditioning (3 seeds) | +1.20 ± 0.04 dB uSDR |
| same encoder, random init | +0.20 dB, so pre-training gives ~+1 dB |
| SFC-CA front end vs. band-split (60 / 256 bands) | +0.92 / +1.81 dB |
| Stage 2 (MIMO, 3 passes) | +0.43 dB |
| Stage 3 (augmentations) | +0.27 dB |
| EMA + no dropout + higher LR | +0.45 dB |

These numbers are the authors'. This repository does not reproduce them: their training data is private.

## Architecture

```
mixture (B, 2, N) @ 44.1 kHz
 ├─ complex STFT (n_fft 2048, hop 441 → 100 Hz, 1025 bins)
 │    └─ SFC-CA encoder: conv stem + 256 learnable band queries cross-attend over all bins
 │         → band tokens (B, T, 256, 512)
 ├─ frozen PupuM2D-Huge (bf16): mono → 24 kHz → log-mel → 33 hidden states (patch embedding + 32 blocks)
 │    → each state average-pooled to 8 bands × 128 = 1024 channels, LayerNorm (no affine)
 │    → linear interpolation 25 Hz → 100 Hz STFT grid            (B, 33, T, 1024)
 │    → 9 gated adapters (before stage 1 and after each stage), output broadcast to all 256 band tokens
 ├─ 8 axial stages: time attention + band attention (d=512, 8 heads × 64, RoPE, FFN ×4)
 └─ SFC-CA decoder: every bin cross-attends over band tokens → complex mask per bin → iSTFT
```

### SFC-CA front end and decoder (`models/stem_fission_unofficial/sfc.py`)

- **Encoder.**
  - A 3×3 conv stem runs over the real/imag × stereo STFT and gives per-bin features (d_sfc = 192).
  - 256 learnable band queries cross-attend over all 1025 bins (8 heads), then a SwiGLU FFN and a projection to d = 512.
- **Positional bias.** Each head has a learnable (bands × bins) additive bias, initialised from a Gaussian in mel
  space. Band *q* starts by attending around its mel-spaced centre. The width is at least one STFT bin, so no
  band is empty at low frequencies.
- **Decoder.** Symmetric: the per-bin stem features (+ learnable bin queries) cross-attend over the band tokens
  with the transposed bias, then a SwiGLU FFN and a linear head output a complex mask per bin, channel and stem.
- **Memory.** Cross-attention runs in row chunks (`sfc_chunk_rows` frames), optionally with activation
  checkpointing.
- **Size.** About 5.7M parameters (the paper reports ~7.0M).

### PupuM2D conditioning (`models/stem_fission_unofficial/pupum2d_features.py`)

- **Preprocessing.** This is an exact copy of the PupuM2D one: 24 kHz, n_fft 1024, hop 240, 128 mels up to
  12 kHz, log with a 1e-5 floor, normalized with the PupuM2D constants (mean −4.09, std 2.02).
- **Patches.** 4×16 patches give 25 Hz × 8 frequency patches. Token order is time-major, as in the original
  (`frequency_first=False`).
- **Frame alignment.** Interpolation uses true frame centres. The centre of patch *t* is (4t+2)·240/24000 s,
  and the centre of STFT frame *j* is j·441/44100 s.
- **Branch.** The `student` (context) encoder is used by default (`pupum2d_branch`).
- **Weights dtype.** The encoder weights are stored in bf16 on the GPU, as in the paper; the mel front end
  stays in fp32.
- **Not a registered submodule.** The encoder lives in a per-(checkpoint, device) cache, so its ~0.8B frozen
  parameters are:
  - not in `model.parameters()`, so the optimizer and the Muon/AdamW split never see them;
  - not in `state_dict()`, so separator checkpoints stay ~250 MB of weights;
  - not copied by `AveragedModel` for EMA.

### Adapters (`CondAdapter` in `stem_fission_unofficial.py`)

Each of the 9 adapters:

1. Fuses the 33 states with its own learnable **per-channel softmax over layers**.
2. Applies `Linear(1024→512)` → depthwise `Conv1d(k=3)` over time → SiLU → `Linear(512→512)`.
3. Scales the result by `tanh(gate)`, where `gate` is zero-initialised (Flamingo/ControlNet style).

At initialisation the conditioned model is therefore exactly the unconditioned one. The 9 adapters together
have about 7.4M parameters (the paper reports 8.0M).

### MIMO refinement (Stage 2/3)

`num_passes > 1` runs the same network several times:

- Pass *k* adds a learnable pass embedding.
- Passes after the first also add the previous source estimates. Each estimate's spectrogram is encoded with
  the same SFC-CA encoder and passed through a per-stem feedback projection.
- Both the embedding and the projections are zero-initialised. A converged single-pass checkpoint therefore
  loads into the multi-pass model and produces identical output at step 0.
- With `num_stems > 1`, mixture consistency is applied after every pass:
  `ŝᵢ += (x − Σŝ)/n`.
- With `detach_passes: true` (default), a pass gets no gradient from the later ones. The paper does not say how the authors
  did it. The [code](https://github.com/SonyResearch/mimo-audio-separation) of the original MIMO paper detaches the
  estimates between passes.
- At inference, passes beyond the trained number reuse the last pass embedding, as in the paper.

### Loss

The loss is computed inside `forward(mix, target)`, like the other MSST RoFormers. The key is in
`INTERNAL_LOSS_MODELS`.

- Each pass: waveform L1 + 5-scale multi-resolution complex-STFT L1 (windows 4096…256, hop 147).
- Total: weighted average over passes with weights `pass_loss_weights` (default 1:2:3).

## Files

| Path | Content |
|---|---|
| `models/stem_fission_unofficial/stem_fission_unofficial.py` | `StemFission` model, adapters, MIMO, loss |
| `models/stem_fission_unofficial/sfc.py` | SFC-CA encoder/decoder, mel positional bias |
| `models/stem_fission_unofficial/pupum2d_features.py` | frozen PupuM2D feature extractor, loader, cache |
| `configs/config_vocals_stem_fission_unofficial_stage1.yaml` | Stage 1: single pass, authentic mixtures |
| `configs/config_vocals_stem_fission_unofficial_stage2.yaml` | Stage 2: 3-pass MIMO |
| `configs/config_vocals_stem_fission_unofficial_stage3.yaml` | Stage 3: 3-pass MIMO + stem-aware augmentations |

## Setup

### Dependencies

On top of the usual MSST training dependencies, you need:

- `timm>=1.0` (for `EvaBlock` with `attn_type='rope'` and `create_rope_embed`);
- `safetensors`;
- `librosa` and `torchaudio`.

Muon is used through `utils/muon.py`, which needs `pytorch_optimizer>=3.8.2,<3.10` (pinned in
`requirements.txt` and the `optimizer-muon` extra; 3.10+ removed names it imports).

Note: MSST pins `timm==0.9.2` for `segm_models`. Installing a newer timm for Stem Fission may affect those
models.

### PupuM2D weights

Weights: [spellbrush/PupuM2D](https://huggingface.co/spellbrush/PupuM2D) (MIT license).
Only `args.json` and `model.safetensors` are needed; `optimizer.bin` is not.

```python
from huggingface_hub import hf_hub_download

for f in ["pupum2dV2_25hz_huge/args.json",
          "pupum2dV2_25hz_huge/checkpoint/step-0500000_loss-0.236214/model.safetensors"]:
    hf_hub_download("spellbrush/PupuM2D", f, local_dir="pretrained/PupuM2D")
```

Then set the folder in the config:

```yaml
model:
  pupum2d_checkpoint: pretrained/PupuM2D/pupum2dV2_25hz_huge
```

How the path is resolved:

- **Folder.** If `pupum2d_checkpoint` is a folder, the newest `model.safetensors` found under it is used, and
  the architecture is read from its `args.json`.
- **File.** A path to the `.safetensors` file also works.
- **Other sizes.** Other PupuM2D sizes (Tiny … Giant) work the same way. The adapter input size follows the
  encoder: `depth + 1` states × `n_mels / 16 × cond_pool_channels` channels.
- **No checkpoint (`null`).** A randomly initialised encoder is built, with a warning. Use this only for smoke
  tests.

## Training

The paper trains one model per stem (vocals, drums, bass; `other` = mixture − the three) in three stages.
The configs are written for vocals; for other stems, change `training.instruments` and
`training.target_instrument`.

**Stage 1**: single pass on authentic mixtures. Paper: 60 epochs × 2048 updates, batch 48, Muon peak LR 6e-4,
500-step warmup, cosine decay, dropout 0, EMA 0.999.

```bash
python train.py --model_type stem_fission_unofficial \
  --config_path configs/config_vocals_stem_fission_unofficial_stage1.yaml \
  --results_path results/stem_fission_unofficial_stage1 \
  --data_path <train_folder> --valid_path <valid_folder> \
  --dataset_type 1 --device_ids 0 --metrics sdr
```

**Stage 2**: convert to a 3-pass MIMO model and fine-tune. Paper: 30 epochs, LR 1.5e-4, pass weights 1:2:3.
Start from the Stage 1 checkpoint. The new parameters (`pass_emb`, `feedback_proj.*`) are zero-initialised
and loaded tolerantly.

```bash
python train.py --model_type stem_fission_unofficial \
  --config_path configs/config_vocals_stem_fission_unofficial_stage2.yaml \
  --start_check_point results/stem_fission_unofficial_stage1/<best>.ckpt \
  --results_path results/stem_fission_unofficial_stage2 \
  --data_path <train_folder> --valid_path <valid_folder> \
  --dataset_type 1 --device_ids 0 --metrics sdr
```

**Stage 3**: same command with `config_vocals_stem_fission_unofficial_stage3.yaml`, starting from the Stage 2 checkpoint.
Paper: 40 epochs, 1-epoch warmup to 1e-4, stem-aware augmentations.

Batch size: the paper used a global batch of 48 × 8 s on 8× H200. On smaller GPUs, combine
`batch_size`, `gradient_accumulation_steps` and DDP (see [Memory and speed](#memory-and-speed)).

## Inference

```bash
python inference.py --model_type stem_fission_unofficial \
  --config_path configs/config_vocals_stem_fission_unofficial_stage1.yaml \
  --start_check_point <model.ckpt> \
  --input_folder <input_folder> --store_dir <output_folder>
```

- **Chunking.** Inference uses the standard MSST overlap-add over 8 s chunks (`inference.num_overlap`).
- **Encoder context.** The encoder sees the same 8 s chunk as the separator; this matches the paper's default
  conditioning context.
- **Number of passes.** For MIMO models, set `model.inference_passes` to choose it. In the paper 3 passes are
  best and a 4th pass adds nothing significant.

## Config reference

`model` section (defaults follow the paper):

| Key | Default | Meaning |
|---|---|---|
| `dim`, `depth`, `heads`, `dim_head`, `ff_mult` | 512, 8, 8, 64, 4 | axial RoFormer core |
| `attn_dropout`, `ff_dropout` | 0.0 | the paper removes dropout (+0.21 dB) |
| `stft_n_fft`, `stft_hop_length`, `stft_win_length` | 2048, 441, 2048 | 100 Hz frame rate at 44.1 kHz |
| `sfc_dim`, `sfc_num_bands`, `sfc_heads`, `sfc_ff_mult` | 192, 256, 8, 4 | SFC-CA front end / decoder |
| `sfc_chunk_rows` | 256 | frames per chunk in bin↔band cross-attention |
| `use_conditioning` | true | enable PupuM2D conditioning |
| `pupum2d_checkpoint` | — | PupuM2D folder or `.safetensors` file |
| `pupum2d_branch` | `student` | `student` (context encoder) or `teacher` (EMA) |
| `pupum2d_weights_dtype` | `bfloat16` | encoder weight dtype on GPU |
| `pupum2d_device` | `null` | run the encoder on another device, e.g. `cuda:1` |
| `pupum2d_model_overrides`, `pupum2d_preprocess_overrides` | `null` | override values from `args.json` |
| `cond_pool_channels` | 128 | channels per frequency band after pooling |
| `adapter_hidden`, `adapter_kernel` | 512, 3 | adapter MLP width, depthwise kernel |
| `num_passes` | 1 | MIMO passes during training (3 in Stages 2–3) |
| `detach_passes` | `true` | no gradient between passes |
| `inference_passes` | `null` | passes at inference (default: `num_passes`) |
| `pass_loss_weights` | 1..P | per-pass loss weights |
| `mixture_consistency` | true | for `num_stems > 1` |
| `multi_stft_*` | as MSST RoFormers | multi-resolution STFT loss |
| `use_torch_checkpoint` | true in configs | activation checkpointing (needed on ≤24 GB GPUs) |

## Memory and speed

Measured on one RTX A4000 (16 GB), PyTorch 2.14 + CUDA 13, Windows, bf16 autocast,
`use_torch_checkpoint: true`, 8 s crops, PupuM2D-Huge on the same GPU:

| | Value |
|---|---|
| Parameters (trainable) | 63.6M: separator 56.2M + adapters 7.4M |
| Encoder weights on GPU | ~1.7 GB (bf16) |
| Training, batch 1 × 8 s | ~12 s per step, peak 14.3 GiB |
| Inference, one 8 s chunk | 2.2 s |
| `inference.py`, 28 s mixture, `num_overlap: 2` | 22.5 s |

Notes:

- **Checkpointing.** Activations are checkpointed per axial stage, with nested checkpoints inside each stage.
  Only 8 stage inputs are kept during the forward pass.
- **Separate encoder GPU.** `pupum2d_device: cuda:1` moves the encoder to another GPU. Only the
  (B, 33, T, 1024) features are copied back.
- **Out of memory.** Reduce `audio.chunk_size` (crop length), `batch_size`, or `dim`/`depth`.
- **Compute cost of the paper schedule.** Stage 1 alone is 60 × 2048 updates × batch 48 ≈ 5.9M crops of 8 s.
  This is far beyond a single 16 GB GPU, so plan for multi-GPU training or a shorter schedule.

## Implementation choices not specified in the paper

| Topic | Paper | This implementation |
|---|---|---|
| Stereo → mono for the encoder | "mono" | mean of channels |
| Resampling 44.1 → 24 kHz | not stated | `torchaudio.transforms.Resample` |
| 1280 → 128 channel pooling | "average-pooled" | mean over groups of 10 consecutive channels |
| Final encoder LayerNorm | not stated | not applied; the 33 raw states are layer-normalized without affine |
| Adapter formula | "gated MLP, hidden 512, depthwise kernel 3, zero-init gates" | MLP with depthwise conv, `tanh(gate)` output scale |
| SFC-CA layer details | d=192, 256 queries, 8 heads, mel-initialised bias, SwiGLU | conv3×3 stem, Gaussian mel-space bias init, pre-norm cross-attention + SwiGLU |
| MIMO feedback signal | "previous source estimates" | estimate spectrogram → shared SFC-CA encoder → zero-init linear projection |
| Stage 3 augmentations | 1–4 per crop from a fixed list | MSST augmentations with independent probabilities (≈1–3 per crop) |
| Muon/AdamW split | "2-D hidden matrices use Muon" | MSST rule `ndim ≥ 2 → Muon`. Bias tables, embeddings and adapter layer weights are stored flat (1-D), so they go to AdamW |

## Known issues and notes

- **PupuM2D and QK-Norm.** The released PupuM2D configs set `qk_norm: true`, but the checkpoints contain no
  `q_norm`/`k_norm` weights.
  - Evaluated with the original PupuM2D training objective on real music:
    - `qk_norm=False` loads every key and gives an M2D loss of ~0.20 (the checkpoint name says 0.236);
    - `qk_norm=True` leaves 288 keys missing, and the loss is ~0.33.
  - The loader therefore infers `qk_norm` from the checkpoint keys, which gives `False` for the released models.
- **PupuM2D repository.** `model/__init__.py` imports a non-existent `.pupum2d` module. This implementation
  does not import the PupuM2D package, so it is not affected.
- **`torch.compile`.** The encoder call is excluded from compilation (`torch.compiler.disable`).

## Verification

Checks done with PupuM2D-Huge on real audio:

- Separator and adapter sizes match the paper within ~1M parameters.
- The encoder is absent from `state_dict()`. EMA adds only the separator (~255 MB).
- At initialisation:
  - the conditioned output equals the unconditioned output (max difference 0);
  - a Stage 1 checkpoint loaded into the 3-pass Stage 2 model gives identical output (max difference 0).
- Adapter gates receive non-zero gradients on the first step.
- End-to-end runs pass:
  - `train.py`: Muon, cosine scheduler, EMA, validation, checkpoint saving;
  - `inference.py`.

## References

- R. Dunn et al., *Stem Fission: Source Separation Using Pre-learned Embeddings*, arXiv:2612.27694, 2026.
- Y. Gu et al., *Frequency-Aware Self-Supervised Music Representation Learning* (PupuM2D), arXiv:2606.25713, 2026.
  [Code](https://github.com/sizigi/PupuM2D), [weights](https://huggingface.co/spellbrush/PupuM2D).
- J. Wang et al., *Mel-Band RoFormer for Music Source Separation*, arXiv:2310.01809, 2023.
- Saijo & Bando, Spectral Feature Compression (SFC), 2026 (cited by Stem Fission for the SFC-CA front end).
- Ikemiya et al., MIMO refinement for source separation, arXiv:2609.07226, 2026.
