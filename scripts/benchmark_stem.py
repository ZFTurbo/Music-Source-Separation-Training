# coding: utf-8
"""
Benchmark of one separated instrument: sound, notes, time and memory.

Every track is a folder, as for validation:

    <data_path>/<track>/mixture.wav        input of the separation
    <data_path>/<track>/<instrument>.wav   optional, reference for the SDR
    <data_path>/<track>/<instrument>.mid   optional, reference for the notes

Separate the tracks with inference.py, then score them. Everything after "--" is given to inference.py:

    python scripts/benchmark_stem.py --instrument piano --data_path datasets/songs --store_dir results/piano \\
        --transcribe "transkun {audio} {midi}" -- \\
        --model_type bs_roformer --config_path config.yaml --start_check_point model.ckpt

Without "--" the files already in --store_dir are scored again. With `--estimate mixture` or
`--estimate reference` the notes are searched in the mixture or in the reference: this shows what
the separation brings, and the best score it could reach.

The notes need `pip install mido mir_eval` and any command that writes a MIDI file from an audio file.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AUDIO_EXTENSIONS = ('.wav', '.flac')


def find_audio(folder: Path, name: str) -> Optional[Path]:
    """
    Path of `name` in a track folder, whatever its audio format, or None.

    The most recent file is used if there are several: a separation with --flac_file
    doesn't replace the .wav of the one before.
    """
    paths = [folder / (name + extension) for extension in AUDIO_EXTENSIONS]
    return max((p for p in paths if p.is_file()), key=lambda p: p.stat().st_mtime, default=None)


def find_tracks(data_path: Path) -> List[Path]:
    """ Folders of `data_path` that contain a mixture, sorted by name. """
    return sorted(p for p in Path(data_path).iterdir() if p.is_dir() and find_audio(p, 'mixture'))


def read_notes(midi_path: Path) -> np.ndarray:
    """
    Notes of a MIDI file as an array of (start, end, pitch, velocity), in seconds.

    A note ends when its key is released: the sustain pedal is not taken into account.
    """
    import mido

    now, playing, notes = 0.0, {}, []
    for message in mido.MidiFile(str(midi_path)):
        now += message.time
        if message.type not in ('note_on', 'note_off'):
            continue
        key = (message.channel, message.note)
        if key in playing:
            start, velocity = playing.pop(key)
            notes.append((start, now, message.note, velocity))
        if message.type == 'note_on' and message.velocity > 0:
            playing[key] = (now, message.velocity)
    notes += [(start, now, pitch, velocity) for (_, pitch), (start, velocity) in playing.items()]
    notes = [n for n in notes if n[1] > n[0]]
    return np.array(sorted(notes), dtype=float).reshape(-1, 4)


def score_notes(reference: np.ndarray, estimate: np.ndarray) -> Dict[str, float]:
    """
    Precision, recall and F1 of the note starts (50 ms of tolerance), and F1 of the notes whose end is right too.
    """
    import mir_eval

    if len(reference) == 0 or len(estimate) == 0:
        score = 1.0 if len(reference) == len(estimate) else 0.0
        return {'precision': score, 'recall': score, 'onset_f1': score, 'offset_f1': score}

    def split(notes):
        return notes[:, :2], mir_eval.util.midi_to_hz(notes[:, 2])

    match = mir_eval.transcription.precision_recall_f1_overlap
    precision, recall, onset_f1, _ = match(*split(reference), *split(estimate), offset_ratio=None)
    offset_f1 = match(*split(reference), *split(estimate))[2]
    return {'precision': precision, 'recall': recall, 'onset_f1': onset_f1, 'offset_f1': offset_f1}


def score_sound(reference_path: Path, estimate_path: Path) -> float:
    """ SDR in dB. A mono file is compared as if both of its channels were the same. """
    from utils.metrics import sdr

    reference, rate = sf.read(str(reference_path), dtype='float32', always_2d=True)
    estimate, estimate_rate = sf.read(str(estimate_path), dtype='float32', always_2d=True)
    if rate != estimate_rate:
        raise ValueError(f"{estimate_path}: {estimate_rate} Hz, but the reference has {rate} Hz")
    if abs(len(reference) - len(estimate)) > rate // 100:
        raise ValueError(f"{estimate_path}: {len(estimate)} samples, but the reference has {len(reference)}")
    length = min(len(reference), len(estimate))
    reference, estimate = np.broadcast_arrays(reference[:length].T, estimate[:length].T)
    return float(sdr(reference[None], estimate[None])[0])


def split_command(command: str) -> List[str]:
    """ Split a command line, keeping the backslashes of Windows paths. """
    if os.name == 'nt':
        return [part.strip('"') for part in shlex.split(command, posix=False)]
    return shlex.split(command)


def transcribe(command: str, audio_path: Path, midi_path: Path) -> None:
    """ Run the transcription command. {audio} and {midi} are replaced by the paths. """
    parts = [p.replace('{audio}', str(audio_path)).replace('{midi}', str(midi_path)) for p in split_command(command)]
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(parts, stdin=subprocess.DEVNULL, capture_output=True)
    if result.returncode != 0 or not midi_path.is_file():
        raise RuntimeError(f"The transcription of {audio_path} failed:\n" + result.stderr.decode(errors='replace')[-2000:])


def run_measured(command: List[str]) -> Tuple[float, Optional[float]]:
    """ Run a command. Returns its duration in seconds and its peak memory in GB (None without psutil). """
    try:
        import psutil
    except ImportError:
        psutil = None

    start = time.perf_counter()
    process = subprocess.Popen(command)
    peak = [0]

    def watch():
        try:
            root = psutil.Process(process.pid)
            while process.poll() is None:
                # a virtual environment may start the real interpreter as a child
                used = 0
                for p in [root] + root.children(recursive=True):
                    info = p.memory_info()
                    used += getattr(info, 'private', info.rss)
                peak[0] = max(peak[0], used)
                time.sleep(0.1)
        except psutil.Error:
            pass

    if psutil is not None:
        threading.Thread(target=watch, daemon=True).start()
    if process.wait() != 0:
        raise RuntimeError(f"The separation failed with code {process.returncode}")
    return time.perf_counter() - start, peak[0] / 1e9 if psutil is not None else None


def separate(tracks: List[Path], instrument: str, store_dir: Path, options: List[str]) -> Dict[str, float]:
    """ Separate the mixtures of all tracks with inference.py and write <store_dir>/<track>/<instrument>.<ext>. """
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        seconds = 0.0
        for track in tracks:
            mixture = find_audio(track, 'mixture')
            shutil.copy(mixture, os.path.join(folder, track.name + mixture.suffix))
            seconds += sf.info(str(mixture)).duration
        if '--instruments' not in options:
            options = options + ['--instruments', instrument]
        duration, memory = run_measured([sys.executable, str(ROOT / 'inference.py'), '--input_folder', folder,
                                         '--store_dir', str(store_dir), '--filename_template', '{file_name}/{instr}',
                                         *options])
    return {'music_seconds': seconds, 'seconds': duration, 'memory_gb': memory}


def score_track(track: Path, args: argparse.Namespace) -> Dict[str, float]:
    """ Scores of one track, only with the references that exist. """
    if args.estimate == 'separated':
        audio = find_audio(args.store_dir / track.name, args.instrument)
        if audio is None:
            raise FileNotFoundError(f"{args.store_dir / track.name} has no {args.instrument}, separate the tracks first")
    else:
        audio = find_audio(track, 'mixture' if args.estimate == 'mixture' else args.instrument)
        if audio is None:  # no reference sound for this track
            return {}

    scores = {}
    reference = find_audio(track, args.instrument)
    if reference is not None and args.estimate != 'reference':
        scores['sdr'] = score_sound(reference, audio)

    notes = track / (args.instrument + '.mid')
    if args.transcribe and notes.is_file():
        midi = args.store_dir / track.name / f'{args.instrument}.{args.estimate}.mid'
        if args.redo_notes or not midi.is_file() or midi.stat().st_mtime < audio.stat().st_mtime:
            transcribe(args.transcribe, audio.resolve(), midi.resolve())
        scores.update(score_notes(read_notes(notes), read_notes(midi)))
    return scores


def average(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """ Mean of every score over the tracks that have it. """
    names = [name for name in ('sdr', 'precision', 'recall', 'onset_f1', 'offset_f1') if any(name in r for r in rows)]
    return {name: float(np.mean([r[name] for r in rows if name in r])) for name in names}


def format_scores(scores: Dict[str, float]) -> str:
    texts = [f"SDR {scores['sdr']:6.2f} dB"] if 'sdr' in scores else []
    texts += [f"{title} {100 * scores[name]:5.1f}" for name, title in (
        ('precision', 'precision'), ('recall', 'recall'), ('onset_f1', 'note starts F1'),
        ('offset_f1', 'starts+ends F1')) if name in scores]
    return '  '.join(texts) or 'nothing to compare'


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    options = None
    if '--' in argv:
        cut = argv.index('--')
        argv, options = argv[:cut], argv[cut + 1:]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_path', type=Path, required=True, help="folder of tracks")
    parser.add_argument('--store_dir', type=Path, required=True, help="folder for the separated files and the scores")
    parser.add_argument('--instrument', type=str, required=True, help="instrument to score, e.g. piano")
    parser.add_argument('--estimate', choices=['separated', 'mixture', 'reference'], default='separated',
                        help="audio to score (default: the separated instrument)")
    parser.add_argument('--transcribe', type=str, default='',
                        help='command that writes the notes of a file, e.g. "transkun {audio} {midi}"')
    parser.add_argument('--redo_notes', action='store_true', help="run the transcription again")
    parser.add_argument('--jobs', type=int, default=1, help="number of tracks to transcribe at the same time")
    args = parser.parse_args(argv)
    args.inference_options = options
    return args


def main(argv: Optional[List[str]] = None) -> Dict[str, float]:
    args = parse_args(argv)
    tracks = find_tracks(args.data_path)
    if not tracks:
        raise SystemExit(f"No folder with a mixture in {args.data_path}")

    report_path = args.store_dir / f'{args.instrument}.{args.estimate}.json'
    report = {'cost': None}
    if args.inference_options is not None:
        report['cost'] = separate(tracks, args.instrument, args.store_dir, args.inference_options)
        # saved now, so that the measure is neither lost nor mixed up with an older one if the scoring fails
        args.store_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=1))
    elif report_path.is_file():
        report['cost'] = json.loads(report_path.read_text())['cost']  # still valid for the same files

    report['tracks'] = {}
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        for track, scores in zip(tracks, pool.map(lambda t: score_track(t, args), tracks)):
            report['tracks'][track.name] = scores
            print(f"{track.name[:40]:40s}  {format_scores(scores)}", flush=True)
    report['mean'] = average(list(report['tracks'].values()))
    print(f"{'mean of ' + str(len(tracks)) + ' tracks':40s}  {format_scores(report['mean'])}")

    if report['cost']:
        cost = report['cost']
        memory = '' if cost['memory_gb'] is None else f", at most {cost['memory_gb']:.1f} GB of memory"
        print(f"{cost['seconds']:.0f} s for {cost['music_seconds']:.0f} s of music "
              f"({cost['seconds'] / cost['music_seconds']:.2f} s per second){memory}")

    args.store_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1))
    return report['mean']


if __name__ == '__main__':
    main()
