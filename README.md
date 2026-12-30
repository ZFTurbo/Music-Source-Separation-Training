# Music Source Separation Universal Training Code

Repository for training models for music source separation. Repository is based on [kuielab code](https://github.com/kuielab/sdx23/tree/mdx_AB/my_submission/src) for [SDX23 challenge](https://github.com/kuielab/sdx23/tree/mdx_AB/my_submission/src). The main idea of this repository is to create training code, which is easy to modify for experiments. Brought to you by [MVSep.com](https://mvsep.com).

## Models

Model can be chosen with `--model_type` arg.

Available models for training:

* MDX23C based on [KUIELab TFC TDF v3 architecture](https://github.com/kuielab/sdx23/). Key: `mdx23c`.
* Demucs4HT [[Paper](https://arxiv.org/abs/2211.08553)]. Key: `htdemucs`.
* VitLarge23 based on [Segmentation Models Pytorch](https://github.com/qubvel/segmentation_models.pytorch). Key: `segm_models`.
* TorchSeg based on [TorchSeg module](https://github.com/qubvel/segmentation_models.pytorch). Key: `torchseg`.
* Band Split RoFormer [[Paper](https://arxiv.org/abs/2309.02612), [Repository](https://github.com/lucidrains/BS-RoFormer)] . Key: `bs_roformer`.
* Mel-Band RoFormer [[Paper](https://arxiv.org/abs/2310.01809), [Repository](https://github.com/lucidrains/BS-RoFormer)]. Key: `mel_band_roformer`.
* Bandsplit/Mel Roformer official [[Paper](https://arxiv.org/abs/2309.02612), [Paper](https://arxiv.org/abs/2310.01809), [Repository](https://github.com/asriverwang/BS-RoFormer)] Key: `mel_roformer_official`, `bs_roformer_official`.
* Swin Upernet [[Paper](https://arxiv.org/abs/2103.14030)] Key: `swin_upernet`.
* BandIt Plus [[Paper](https://arxiv.org/abs/2309.02539), [Repository](https://github.com/karnwatcharasupat/bandit)] Key: `bandit`.
* SCNet [[Paper](https://arxiv.org/abs/2401.13276), [Official Repository](https://github.com/starrytong/SCNet), [Unofficial Repository](https://github.com/amanteur/SCNet-PyTorch)] Key: `scnet`.
* BandIt v2 [[Paper](https://arxiv.org/abs/2407.07275), [Repository](https://github.com/kwatcharasupat/bandit-v2)] Key: `bandit_v2`.
* Apollo [[Paper](https://arxiv.org/html/2409.08514v1), [Repository](https://github.com/JusperLee/Apollo)] Key: `apollo`.
* BSMamba2 [[Paper](https://arxiv.org/abs/2508.14556), [Repository](https://github.com/EuiYeonKim/BSMamba2)] Key: `bs_mamba2`.
* Conformer [[Paper](https://arxiv.org/abs/2005.08100), [Repository](https://github.com/lucidrains/conformer)] Key: `conformer`.
* DTTNet [[Paper](https://arxiv.org/abs/2309.08684), [Repository](https://github.com/junyuchen-cjy/DTTNet-Pytorch)] Key: `dttnet`.
* BS Conformer Key: `bs_conformer`
* SCNet Tran Key: `scnet_tran`.
* SCNet Masked Key: `scnet_masked`.
* SC-Former Key: `sc_former` (old key `scnet_roformer` still works).
* SubRoformer [[Paper](https://arxiv.org/abs/2611.08130), [Repository](https://github.com/ArchiMickey/SubRoformer), [Official weights](https://huggingface.co/archimickey/SubRoformer/tree/main)] Key: `sub_roformer`.
* DBS - Dynamic-Band-Splitting  [[Paper](https://arxiv.org/pdf/2610.14993), [Repository](https://github.com/JusperLee/Dynamic-Band-Splitting)] Key: `dbs_bsrnn`, `dbs_mel_roformer`, `dbs_bs_roformer`.
* VitMel_RoFormer [[Repository](https://github.com/qiuqiangkong/music_source_separation)] Key: `vit_mel_roformer`.
* DeFormer, 12 stems [[Paper](https://arxiv.org/abs/2612.27220), [Repository](https://github.com/facebookresearch/DeFormer), [Weights](https://huggingface.co/facebook/DeFormer), [Docs](docs/deformer.md)] Key: `deformer`. **Non-commercial:** its code in `models/deformer` and the weights are CC-BY-NC 4.0.
* Stem Fission, official networks and weights [[Paper](https://arxiv.org/abs/2612.27694), [Repository](https://github.com/facebookresearch/stem-fission), [Weights](https://huggingface.co/facebook/stem-fission), [Docs](docs/stem_fission.md)] Key: `stem_fission`.
* Stem Fission (unofficial re-implementation) [[Paper](https://arxiv.org/abs/2612.27694), [PupuM2D encoder weights](https://huggingface.co/spellbrush/PupuM2D), [Docs](docs/stem_fission_unofficial.md)] Key: `stem_fission_unofficial`.
* SC-Former Fission (SC-Former with Stem Fission-style PupuM2D conditioning, not from the paper) [[Docs](docs/sc_former_fission.md)] Key: `sc_former_fission`.
* DR-RoFormer (Dual-Rate RoFormer, vocals) [[Paper](https://doi.org/10.5281/zenodo.24891525), [Repository](https://github.com/orenegaillard/DR-RoFormer), [Docs](docs/dr_roformer.md)] Key: `dr_roformer`.


1. **Note 1**: For `segm_models` there are many different encoders is possible. [Look here](https://github.com/qubvel/segmentation_models.pytorch#encoders-).
2. **Note 2**: Thanks to [@lucidrains](https://github.com/lucidrains) for recreating the RoFormer models based on papers.
3. **Note 3**: For `torchseg` gives access to more than 800 encoders from `timm` module. It's similar to `segm_models`.

## How to: Train

The source repository requires PyTorch 2.6 or newer. Use a matching torchaudio build and a CUDA-enabled PyTorch build for GPU training.

To train model you need to:

1) Choose model type with option `--model_type`, including: `mdx23c`, `htdemucs`, `segm_models`, `mel_band_roformer`, `bs_roformer`.
2) Choose location of config for model `--config_path` `<config path>`. You can find examples of configs in [configs folder](configs/). Prefixes `config_musdb18_` are examples for [MUSDB18 dataset](https://sigsep.github.io/datasets/musdb.html).
3) If you have a check-point from the same model or from another similar model you can use it with option: `--start_check_point` `<weights path>`
4) Choose path where to store results of training `--results_path` `<results folder path>`

### Training example

```bash
python train.py \
    --model_type mel_band_roformer \
    --config_path configs/config_mel_band_roformer_vocals.yaml \
    --start_check_point results/model.ckpt \
    --results_path results/ \
    --data_path 'datasets/dataset1' 'datasets/dataset2' \
    --valid_path datasets/musdb18hq/test \
    --num_workers 4 \
    --device_ids 0
```

All training parameters are [here](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/utils/settings.py#L20).

### Training with LoRA

Look here: [LoRA training](docs/LoRA.md)

## How to: Inference

### Inference example

```bash
python inference.py \
    --model_type mdx23c \
    --config_path configs/config_mdx23c_musdb18.yaml \
    --start_check_point results/last_mdx23c.ckpt \
    --input_folder input/wavs/ \
    --store_dir separation_results/
```

To save only some of the stems, add `--instruments`, e.g. `--instruments vocals drums`. By default all stems are saved.

All inference parameters are [here](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/utils/settings.py#L130).
Convert models to ONNX and TensorRT formats [here](https://github.com/ZFTurbo/MSS_ONNX_TensorRT).

## Useful notes

* All batch sizes in config are adjusted to use with single NVIDIA A6000 48GB. If you have less memory please adjust correspodningly in model config `training.batch_size` and `training.gradient_accumulation_steps`.
* It's usually always better to start with old weights even if shapes not fully match. Code supports loading weights for not fully same models (but it must have the same architecture). Training will be much faster.

## Code description

* `configs/config_*.yaml` - configuration files for models
* `models/*` - set of available models for training and inference
* `utils/dataset.py` - dataset which creates new samples for training
* `gui/gui-wx.py` - GUI interface for code
* `inference.py` - process folder with music files and separate them
* `train.py` - main training code for single GPU
* `train_ddp.py` - training code for Multi GPU config. Faster than `train.py`. Use it for 2 or more GPUs.
* `utils/*` - common functions used by train/valid
* `valid.py` - validation of model with metrics
* `ensemble.py` - useful script to ensemble results of different models to make results better (see [docs](docs/ensemble.md)).   

## Pre-trained models

Look here: [List of Pre-trained models](docs/pretrained_models.md)

If you trained some good models, please, share them. You can post config and model weights [in this issue](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/1).

## Dataset types

Look here: [Dataset types](docs/dataset_types.md)

## Augmentations

Look here: [Augmentations](docs/augmentations.md)

## Graphical user interface

Look here: [GUI documentation](docs/gui.md) or see tutorial on [Youtube](https://youtu.be/M8JKFeN7HfU)

## Package installation

```bash
pip install msst
```
- [Getting started](docs/getting_started.md) — getting started with MSST package
- [Python API](docs/python_api.md) — signatures, parameters, return values, and errors.
- [Command-line interface](docs/cli.md) — command syntax and shell examples.
- [Compatibility](docs/compatibility.md) — model extras, devices, and audio formats.
- [Experiments](docs/experiments.md) — portable organization and tracking.

## Citation

* [MSST paper](https://arxiv.org/abs/2607.23395)
* [Benchmarks paper](https://reference-global.com/download/article/10.5334/tismir.366.pdf)

```text
@misc{solovyev2026musicsourceseparationtrainingmsstunifiedframework,
  title={Music-Source-Separation-Training (MSST): A Unified Framework for Training and Evaluating Music Demixing Models}, 
  author={Roman Solovyev and Ilya Kiselev and Alexander Stempkovskiy and Tatiana Gabruseva},
  year={2026},
  eprint={2607.23395},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2607.23395}, 
}

@article{solovyev2026evaluation,
  title={Evaluation Platform and Benchmarks for Music Source Separation},
  author={Solovyev, Roman and Habruseva, Tatiana and Bonnot, Jeremy and Stempkovskiy, Alexander and van Wijnen, Ferdinand},
  journal={Transactions of the International Society for Music Information Retrieval},
  volume={9},
  number={1},
  pages={625--639},
  year={2026},
  publisher={Ubiquity Press}
}
```

## Automatic batch calibration

Use `--do_max_batch` for opt-in single-GPU calibration before training. See [usage, limits and Slurm checks](docs/auto_batch.md).
