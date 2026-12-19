# DR-RoFormer

DR-RoFormer (Dual-Rate RoFormer) is a 2-stem vocals / instrumental separator.
Code, paper and training details: [orenegaillard/DR-RoFormer](https://github.com/orenegaillard/DR-RoFormer),
paper [doi:10.5281/zenodo.24891525](https://doi.org/10.5281/zenodo.24891525). Key: `dr_roformer`.

## The model

The mixture's STFT (n_fft 2048, hop 441) is compressed to 60 tokens per frame by a learned cross-attention
tokenizer (SFC-CA) with a mel-band prior. A short fine path at 100 frames/s keeps local detail. A deep axial
RoPE Transformer runs on 4x-time-patched tokens (25 frames/s). A gated (GEGLU) fusion merges the two paths,
and a decoder predicts one complex mask for the target stem.

With `target_instrument: vocals` the model predicts vocals only. Use `--extract_instrumental` to get the
instrumental as `mixture - vocals`, so the two outputs sum exactly to the mixture. The model does not depend
on which stem is the target, so `target_instrument: other` trains an instrumental model with the same code.

The model computes its own loss (waveform L1 + multi-resolution STFT L1, as `mel_band_roformer`), so it is in
`INTERNAL_LOSS_MODELS`.

## Configs

| Config | Parameters | Use |
|---|---|---|
| `configs/config_vocals_dr_roformer.yaml` | 88.39M (M) | Matches the v0.1 weights below. The training block is set up for fine-tuning from them. |
| `configs/config_vocals_dr_roformer_s.yaml` | 14.86M (S) | The small model of the paper, for cheap experiments from scratch (lr 3e-4, 500 warmup steps, cosine; needs `transformers`). No weights. |

## Weights

`dr_roformer_M_vocals_v0.1.ckpt` (354 MB) from the
[v0.1 release](https://github.com/orenegaillard/DR-RoFormer/releases/tag/v0.1).

- MVSep Multisong ([entry 11498](https://mvsep.com/quality_checker/entry/11498)): vocals SDR 9.54
  (fullness 14.64, bleedless 33.85), instrumental SDR 15.85.
- This is below the best public vocal models (for example viperx's BS-RoFormer ep 317 scores 10.87 there).
  It is a research checkpoint: the body was initialised from viperx's BS-RoFormer ep 317 and trained for
  22k steps (effective batch 32) on about 11.5k songs. Details in the repository README.

```bash
python inference.py --model_type dr_roformer --config_path configs/config_vocals_dr_roformer.yaml \
  --start_check_point dr_roformer_M_vocals_v0.1.ckpt --input_folder songs/ --store_dir out/ --extract_instrumental
```

Fine-tuning from the weights:

```bash
python train.py --model_type dr_roformer --config_path configs/config_vocals_dr_roformer.yaml \
  --start_check_point dr_roformer_M_vocals_v0.1.ckpt --data_path data/train --valid_path data/valid \
  --results_path results/dr_roformer --dataset_type 1 --device_ids 0
```

## Precision and memory

- The STFT, the iSTFT, the normalisation statistics and the residual stream are kept in fp32, so fp16 AMP
  (T4) and bf16 AMP (`training.amp_dtype: bfloat16`) both train without NaNs.
- `--half` inference is not supported: the model does not have the `band_split` / `layers` /
  `mask_estimators` layout it expects, so it is ignored with a warning. Use the default AMP inference.
- `use_torch_checkpoint: true` (default in both configs) trades speed for memory. The S config trains at
  batch 8 with 8 s chunks on a 16 GB T4 in fp16.

## Licence

MIT, as the rest of this repository. The code is original: the components are re-implemented from the
papers cited in the repository's `DESIGN.md`, no third-party code is copied.

## Citation

```bibtex
@misc{gaillard2026drroformer,
  title     = {{DR-RoFormer}: A Dual-Rate {RoPE} Transformer for Vocal/Instrumental Separation,
               with Matched Comparisons to {Mel-Band RoFormer}},
  author    = {Gaillard, Or{\`e}ne},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24891525},
  url       = {https://doi.org/10.5281/zenodo.24891525},
  note      = {Preprint}
}
```
