# Extract one instrument

How to keep only one instrument of a song, on a computer without an NVIDIA GPU. The example extracts the piano with
the [MVSep Mega 53 model](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21)
(BS Roformer, 53 stems, MIT licence).

## Quick start

Download the [config](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems.yaml)
and the [weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt)
(1.4 GB). Then write a smaller checkpoint with only the stems that are needed (152 MB), once:

```bash
python scripts/keep_instruments.py --model_type bs_roformer \
  --config_path mvsep_mega_model_bs_roformer_53_stems.yaml \
  --start_check_point mvsep_mega_model_bs_roformer_53_stems_v1.ckpt \
  --instruments piano vocal drums bass --output_file piano/piano.ckpt
```

Extract the piano of all songs of a folder:

```bash
python inference.py --model_type bs_roformer --config_path piano/piano.yaml --start_check_point piano/piano.ckpt \
  --input_folder songs --store_dir output --instruments piano --num_overlap 1.1 --silence_threshold 35
```

The result is `output/<song>/piano.wav`. For the best quality, in twice the time, add
`--remove_first vocal drums bass`.

## Options

They all work with other models and instruments, but were only measured on the piano of this model. Without them,
the result is the same as before.

| Option | What it does |
|---|---|
| `--instruments piano` | Computes only the piano. Same sound, much less memory. |
| `--num_overlap 1.1` | Chunks overlap by a tenth instead of a half: almost twice as fast on long files. |
| `--silence_threshold 35` | Silences the piano where it stays 35 dB below the song for at least 3 seconds. The model leaves a faint rest of the other instruments there. |
| `--remove_first vocal drums bass` | Extracts these stems first, removes them from the song, then extracts the piano. Doubles the time. |

**Intel GPU.** With `pip install torch --index-url https://download.pytorch.org/whl/xpu`, `bs_roformer` models run on
an Intel GPU. `--force_cpu` disables it. Other models stay on CPU.

## Time and memory

A 60 second passage on a laptop: Intel Core Ultra 5 135H (14 cores), 16 GB of memory, Windows 11, PyTorch 2.15.
Loading the model is included.

| | Time | Memory |
|---|---:|---:|
| Before these options, all 53 stems, CPU | 6 min 39 s | 17.5 GB |
| Quick start, CPU | 1 min 59 s | 3.1 GB |
| Quick start, integrated Arc GPU | 1 min 00 s | 5.7 GB |
| Best quality, CPU | 3 min 57 s | 3.6 GB |
| Best quality, integrated Arc GPU | 1 min 51 s | 6.2 GB |

## Notes found in the extracted piano

The extracted piano is transcribed with [Transkun](https://github.com/Yujia-Yan/Transkun), and the notes are compared
with the real ones. The score is the F1 of the note starts, with 50 ms of tolerance, as an average of all pieces.

| | 18 songs, 60 s | 10 mixes, 20 s | 70 concerto excerpts, 12 s |
|---|---:|---:|---:|
| Song, without extraction | 59.8 | 81.8 | 85.2 |
| Before these options | 87.5 | 96.0 | 97.2 |
| Quick start | **92.5** | 96.0 | 97.2 |
| Best quality | **93.2** | 96.4 | 97.2 |
| Real piano alone | not available | 97.4 | 98.5 |

Sound of the piano (SDR, dB):

| | 10 mixes | 70 concerto excerpts |
|---|---:|---:|
| Before these options | 17.4 | 12.4 |
| Quick start | 17.3 | 12.4 |
| Best quality | 17.5 | 12.4 |

**The pieces**

- Songs: [Slakh](http://www.slakh.com/), played by virtual instruments, with an acoustic piano and no other keyboard.
- Mixes: recordings of a real piano
  ([Saarland Music Data](https://www.audiolabs-erlangen.de/resources/MIR/SMD/midi)) with the voice, drums and bass of
  real songs ([MUSDB18](https://sigsep.github.io/datasets/musdb.html)).
- Concertos: piano and orchestra from [PCD-K](https://zenodo.org/records/21528883).

The settings were chosen on half of the songs and mixes, and on a few private songs. They were then confirmed on the
other half.

## Limits

- **Some songs get worse.** With the quick start, 12 of the 18 songs improve and 3 lose up to 1.6 points. With the best
  quality, 13 improve and 4 lose up to 3.0 points. Three songs with long parts without piano explain most of the gain.
- **The best quality is not always better.** It brings nothing on the concertos.
- **The sound is a little muffled.** Above 8 kHz the extracted piano is about 9 dB too quiet (10 mixes). The voice and
  the drums are much louder there.
- **A very soft piano under a loud song can be silenced.** In one of the 10 mixes this removes one right note of 53,
  only with the best quality. A soft solo is kept, because the level is compared with the song at the same moment.
- **Note ends are less reliable.** On the songs, the F1 of the notes whose end is right too is only 49.
- Files of 20 seconds or less are not faster with `--num_overlap 1.1`.
- Mel-Band RoFormer and Mel-Band Conformer models make the graphics driver restart on the Intel GPU of this laptop.
  This is why only `bs_roformer` uses it.
- The training data of the model is not public. The public test pieces may have been part of it.
- Not tested: NVIDIA GPUs, macOS, Linux, other Intel GPUs, other transcription tools.

## What did not help

Change of the F1 on the 9 songs used to choose the settings:

| Idea | Change |
|---|---:|
| Chunks of 10 s instead of 20 s, overlap 1.25 (60 s passages) | -0.5 |
| Average of the `piano` and `keys` stems | -1.1 |
| `keys` instead of `piano` | -2.2 |
| Removing ten stems first (with three: +2.4) | -0.9 |
| `--use_tta`, for three times the time | +0.1 |

## Measure your own model

`scripts/benchmark_stem.py` made these tables. It separates a folder of tracks, then scores the sound, the notes, the
time and the memory, with any transcription command. See `python scripts/benchmark_stem.py --help`.

Options and measurements by [leo-grnd](https://github.com/leo-grnd).
