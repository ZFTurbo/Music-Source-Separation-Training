# DeFormer (third-party code, CC-BY-NC 4.0)

The Python files in this folder (`__init__.py`, `deformer.py`, `blocks.py`, `layers.py`, `sparse.py`)
are copied without changes from the `deformer/model/` package of
[facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer), commit
[`5adac7a7b51dab825457565a207fcfaae3d838cd`](https://github.com/facebookresearch/DeFormer/tree/5adac7a7b51dab825457565a207fcfaae3d838cd/deformer/model).

**Adapted file.** `lowmem.py` is adapted from the upstream `deformer/model/deformer.py` and
`deformer/model/blocks.py`, and is under the same license.

- **What changed.** For inference only, it runs the De-Mix attention sequences and the decoder slots in chunks,
  so one 4 s window fits a 16 GB GPU.
- **What did not change.** The weights, the math and the training forward pass are unchanged.

**Copyright.** Copyright (c) Meta Platforms, Inc. and affiliates.

**License.** These files are licensed under the
[Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/)
license (CC-BY-NC 4.0). Its full text is in [`LICENSE`](LICENSE) in this folder. The "LICENSE file in the root
directory" that the file headers mention is that file.

- **Non-commercial use only.** Commercial use of this code is not permitted.
- **The rest of the repository stays MIT.** The license of Music-Source-Separation-Training covers everything
  outside this folder.
- **The released weights are also CC-BY-NC 4.0.** They are published at
  [facebook/DeFormer](https://huggingface.co/facebook/DeFormer).

**Paper.** Or Tal and Yossi Adi, "DeFormer: Latent-Based Music Source Separation Beyond Four Stems", ICLR 2027,
[arXiv:2612.27220](https://arxiv.org/abs/2612.27220).

**What is not copied.** Not copied here:

- **Data and loss code:** the upstream training objective, the adversarial fine-tuning, the data pipeline and the
  `Separator` class.
- **Release checkpoint loading:** MSST reads the release checkpoint format through its own MIT code in
  `utils/model_utils.py`.

See [docs/deformer.md](../../docs/deformer.md).
