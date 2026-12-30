# Stem Fission (third-party code, MIT)

`encoder.py`, `separator.py` and `rotary.py` are adapted from the `stem_fission/` package of
[facebookresearch/stem-fission](https://github.com/facebookresearch/stem-fission), commit
[`68b464e`](https://github.com/facebookresearch/stem-fission/tree/68b464e/stem_fission).
Copyright (c) Meta Platforms, Inc. and affiliates, [MIT license](LICENSE).

**What changed.** The weights and the math are the same. Only this was edited:

- `encoder.py`: import paths.
- `rotary.py`: `torch.compile` gets the rotation in real numbers instead of complex ones, which it cannot fuse.
- `separator.py`:
  - `forward_passes` returns the estimates after every refinement pass, for the training loss;
  - `use_checkpoint` and `checkpoint_chunks` save memory in training.

`stem_fission.py` is the part written for this repository: the model interface, the loading of weights and the loss.

**Weights.** They are not included. They are published at
[facebook/stem-fission](https://huggingface.co/facebook/stem-fission) under the MIT license. The encoder weights
are derived from [PupuM2D](https://github.com/sizigi/PupuM2D) and are also covered by its
[MIT license](LICENSE_PupuM2D).
