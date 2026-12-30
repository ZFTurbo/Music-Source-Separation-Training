import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import benchmark_stem

try:
    import mido
    import mir_eval  # noqa: F401
    HAS_NOTE_PACKAGES = True
except ImportError:
    HAS_NOTE_PACKAGES = False

RATE = 44100

# stands for a transcription program: copies the notes saved next to the audio file
COPY_NOTES = "import pathlib, shutil, sys; shutil.copy(pathlib.Path(sys.argv[1]).with_suffix('.heard.mid'), sys.argv[2])"


def write_midi(path, notes):
    """ notes: (start, end, pitch, velocity), in seconds """
    events = sorted([(s, 1, p, v) for s, e, p, v in notes] + [(e, 0, p, 0) for s, e, p, v in notes])
    midi = mido.MidiFile(ticks_per_beat=960)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    last = 0
    for time, on, pitch, velocity in events:
        tick = round(mido.second2tick(time, 960, 500000))
        track.append(mido.Message('note_on' if on else 'note_off', note=pitch, velocity=velocity, time=tick - last))
        last = tick
    midi.save(str(path))


class TestSound(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, audio, rate=RATE):
        sf.write(str(self.root / name), audio, rate, subtype='FLOAT')
        return self.root / name

    def test_sdr_of_a_known_error(self):
        reference = np.random.default_rng(0).normal(0, 0.1, (RATE, 2)).astype(np.float32)
        a = self.write('a.wav', reference)
        # an error of one tenth of the signal is 20 dB below it
        self.assertAlmostEqual(benchmark_stem.score_sound(a, self.write('b.wav', reference * 0.9)), 20, places=2)

    def test_mono_reference_and_stereo_estimate(self):
        reference = np.random.default_rng(0).normal(0, 0.1, RATE).astype(np.float32)
        stereo = np.stack([reference, reference], axis=1) * 0.9
        score = benchmark_stem.score_sound(self.write('a.wav', reference), self.write('b.wav', stereo))
        self.assertAlmostEqual(score, 20, places=2)

    def test_files_that_cannot_be_compared(self):
        a = self.write('a.wav', np.zeros((RATE, 2)))
        with self.assertRaisesRegex(ValueError, 'Hz'):
            benchmark_stem.score_sound(a, self.write('b.wav', np.zeros((RATE, 2)), 48000))
        with self.assertRaisesRegex(ValueError, 'samples'):
            benchmark_stem.score_sound(a, self.write('c.wav', np.zeros((RATE // 2, 2))))

    def test_most_recent_format_is_used(self):
        self.assertIsNone(benchmark_stem.find_audio(self.root, 'a'))
        wav = self.write('a.wav', np.zeros((100, 2)))
        flac = self.root / 'a.flac'
        sf.write(str(flac), np.zeros((100, 2)), RATE)
        for older, newer in ((wav, flac), (flac, wav)):
            os.utime(older, (1000, 1000))
            os.utime(newer, (2000, 2000))
            self.assertEqual(benchmark_stem.find_audio(self.root, 'a'), newer)


class TestCommand(unittest.TestCase):
    def test_options_after_the_separator_go_to_inference(self):
        args = benchmark_stem.parse_args(['--data_path', 'a', '--store_dir', 'b', '--instrument', 'piano',
                                          '--', '--model_type', 'bs_roformer', '--force_cpu'])
        self.assertEqual(args.inference_options, ['--model_type', 'bs_roformer', '--force_cpu'])
        args = benchmark_stem.parse_args(['--data_path', 'a', '--store_dir', 'b', '--instrument', 'piano'])
        self.assertIsNone(args.inference_options)

    def test_command_with_spaces_in_a_path(self):
        self.assertEqual(benchmark_stem.split_command('"my folder/transkun" {audio} {midi}'),
                         ['my folder/transkun', '{audio}', '{midi}'])

    @unittest.skipUnless(os.name == 'nt', 'Windows paths')
    def test_backslashes_are_kept(self):
        self.assertEqual(benchmark_stem.split_command('C:\\tools\\transkun.exe {audio}'),
                         ['C:\\tools\\transkun.exe', '{audio}'])

    def test_duration_and_memory_of_a_command(self):
        # keeps 200 MB for a while
        code = "import time; x = bytearray(200_000_000); time.sleep(1)"
        seconds, memory = benchmark_stem.run_measured([sys.executable, '-c', code])
        self.assertGreater(seconds, 1)
        if memory is not None:
            self.assertGreater(memory, 0.2)
            self.assertLess(memory, 0.4)

    def test_failed_command(self):
        with self.assertRaisesRegex(RuntimeError, 'code 3'):
            benchmark_stem.run_measured([sys.executable, '-c', 'raise SystemExit(3)'])


@unittest.skipUnless(HAS_NOTE_PACKAGES, 'mido and mir_eval are needed')
class TestNotes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_read_notes(self):
        notes = [(0.5, 1.0, 60, 80), (0.5, 2.0, 64, 70), (1.0, 1.5, 60, 60)]  # the first key is played again at once
        write_midi(self.root / 'a.mid', notes)
        np.testing.assert_allclose(benchmark_stem.read_notes(self.root / 'a.mid'), notes, atol=1e-3)

    def test_note_still_on_at_the_end_of_the_file(self):
        midi = mido.MidiFile(ticks_per_beat=960)
        midi.tracks.append(mido.MidiTrack([mido.Message('note_on', note=60, velocity=50, time=0),
                                           mido.Message('note_on', note=62, velocity=50, time=960),
                                           mido.Message('note_off', note=62, time=960)]))
        midi.save(str(self.root / 'a.mid'))
        np.testing.assert_allclose(benchmark_stem.read_notes(self.root / 'a.mid'), [(0, 1, 60, 50), (0.5, 1, 62, 50)])

    def test_score_notes(self):
        reference = np.array([(0, 1, 60, 80), (1, 2, 62, 80), (2, 3, 64, 80), (3, 4, 65, 80)], dtype=float)
        # right, 100 ms late, ends too early, missing, and one note that nobody played
        estimate = np.array([(0, 1, 60, 80), (1.1, 2, 62, 80), (2, 2.3, 64, 80), (3, 4, 70, 80)], dtype=float)
        scores = benchmark_stem.score_notes(reference, estimate)
        self.assertEqual({k: round(v, 6) for k, v in scores.items()},
                         {'precision': 0.5, 'recall': 0.5, 'onset_f1': 0.5, 'offset_f1': 0.25})

    def test_no_note(self):
        some, nothing = np.array([(0, 1, 60, 80)], dtype=float), np.zeros((0, 4))
        self.assertEqual(benchmark_stem.score_notes(some, nothing)['onset_f1'], 0)
        self.assertEqual(benchmark_stem.score_notes(nothing, some)['onset_f1'], 0)
        self.assertEqual(benchmark_stem.score_notes(nothing, nothing)['onset_f1'], 1)

    def make_track(self, name, heard, with_reference=True):
        """ a track of two notes, and the notes that the transcription finds in each file """
        track, store = self.root / 'data' / name, self.root / 'store' / name
        track.mkdir(parents=True)
        store.mkdir(parents=True)
        audio = np.random.default_rng(0).normal(0, 0.1, (RATE // 10, 2)).astype(np.float32)
        played = [(0, 1, 60, 80), (1, 2, 62, 80)]
        write_midi(track / 'piano.mid', played)
        sf.write(str(track / 'mixture.wav'), audio * 1.5, RATE, subtype='FLOAT')
        write_midi(track / 'mixture.heard.mid', played + [(0, 1, 40, 80), (1, 2, 41, 80)])
        if with_reference:
            sf.write(str(track / 'piano.wav'), audio, RATE, subtype='FLOAT')
            write_midi(track / 'piano.heard.mid', played)
        sf.write(str(store / 'piano.wav'), audio * 0.9, RATE, subtype='FLOAT')
        write_midi(store / 'piano.heard.mid', played[:heard])

    def run_main(self, *options):
        script = self.root / 'copy_notes.py'
        script.write_text(COPY_NOTES)
        command = f'"{sys.executable}" "{script}" {{audio}} {{midi}}'
        return benchmark_stem.main(['--data_path', str(self.root / 'data'), '--store_dir', str(self.root / 'store'),
                                    '--instrument', 'piano', '--transcribe', command, *options])

    def test_separated_mixture_and_reference(self):
        self.make_track('first', heard=2)
        self.make_track('second', heard=1, with_reference=False)
        (self.root / 'data' / 'not a track').mkdir()

        scores = self.run_main()
        self.assertAlmostEqual(scores['sdr'], 20, places=2)  # only the first track has a reference
        self.assertAlmostEqual(scores['recall'], 0.75)
        self.assertAlmostEqual(scores['precision'], 1)
        saved = json.loads((self.root / 'store' / 'piano.separated.json').read_text())
        self.assertEqual(list(saved['tracks']), ['first', 'second'])

        self.assertAlmostEqual(self.run_main('--estimate', 'mixture')['precision'], 0.5)
        reference = self.run_main('--estimate', 'reference')
        self.assertEqual(reference['onset_f1'], 1)
        self.assertNotIn('sdr', reference)  # the reference is not compared with itself

    def test_several_tracks_at_the_same_time(self):
        for i in range(5):
            self.make_track(f'track {i}', heard=1 + i % 2)
        expected = self.run_main('--redo_notes')
        self.assertEqual(self.run_main('--redo_notes', '--jobs', '4'), expected)
        saved = json.loads((self.root / 'store' / 'piano.separated.json').read_text())
        self.assertEqual([round(s['recall'], 6) for s in saved['tracks'].values()], [0.5, 1, 0.5, 1, 0.5])

    def test_notes_are_searched_again_when_the_sound_changes(self):
        self.make_track('first', heard=1)
        self.assertAlmostEqual(self.run_main()['recall'], 0.5)
        store = self.root / 'store' / 'first'
        write_midi(store / 'piano.heard.mid', [(0, 1, 60, 80), (1, 2, 62, 80)])
        self.assertAlmostEqual(self.run_main()['recall'], 0.5)  # saved notes
        newer = (store / 'piano.separated.mid').stat().st_mtime + 10
        os.utime(store / 'piano.wav', (newer, newer))
        self.assertAlmostEqual(self.run_main()['recall'], 1)

    def test_missing_separation(self):
        self.make_track('first', heard=1)
        (self.root / 'store' / 'first' / 'piano.wav').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'separate the tracks first'):
            self.run_main()

    def test_failed_transcription_is_reported(self):
        self.make_track('first', heard=1)
        (self.root / 'store' / 'first' / 'piano.heard.mid').unlink()
        with self.assertRaisesRegex(RuntimeError, 'FileNotFoundError'):
            self.run_main()

    def test_separation_is_measured(self):
        self.make_track('first', heard=2)
        commands = []

        def run(command):
            folder = command[command.index('--input_folder') + 1]
            commands.append((command, sorted(os.listdir(folder))))
            return 2.0, 1.5

        with patch.object(benchmark_stem, 'run_measured', run):
            self.run_main('--', '--force_cpu')
        command, files = commands[0]
        self.assertEqual(files, ['first.wav'])
        self.assertEqual(command[command.index('--instruments') + 1], 'piano')
        self.assertIn('--force_cpu', command)
        cost = json.loads((self.root / 'store' / 'piano.separated.json').read_text())['cost']
        self.assertEqual((cost['seconds'], cost['memory_gb']), (2.0, 1.5))
        self.assertAlmostEqual(cost['music_seconds'], 0.1)
        self.run_main()  # scoring again keeps the measure
        self.assertEqual(json.loads((self.root / 'store' / 'piano.separated.json').read_text())['cost'], cost)

    def test_measure_is_kept_when_the_scoring_fails(self):
        self.make_track('first', heard=2)
        report = self.root / 'store' / 'piano.separated.json'
        with patch.object(benchmark_stem, 'run_measured', lambda command: (2.0, 1.5)):
            self.run_main('--')
        with patch.object(benchmark_stem, 'run_measured', lambda command: (3.0, 2.5)):
            with patch.object(benchmark_stem, 'score_track', side_effect=RuntimeError('no notes')):
                with self.assertRaisesRegex(RuntimeError, 'no notes'):
                    self.run_main('--')
        self.run_main()  # the measure of the second separation, not of the first one
        cost = json.loads(report.read_text())['cost']
        self.assertEqual((cost['seconds'], cost['memory_gb']), (3.0, 2.5))


if __name__ == '__main__':
    unittest.main()
