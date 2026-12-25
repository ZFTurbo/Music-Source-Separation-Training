import ntpath
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from scripts import redact_config, trim

SCRIPTS = (
    (trim, 'input_directory', 'output_directory', 'tests'),
    (redact_config, 'orig_config', 'new_config', 'tests_cache'),
)


class TestScriptDefaultOutput(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.realpath(tmp.name)
        work = os.path.join(self.root, 'work', 'repo')
        os.makedirs(work)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(work)

    def default_output(self, module, source_arg, output_arg, source):
        return getattr(module.parse_args({source_arg: source}), output_arg)

    def test_trim_keeps_absolute_source(self):
        source = os.path.join(self.root, 'dataset')
        song = os.path.join(source, 'song', 'vocals.wav')
        os.makedirs(os.path.dirname(song))
        sf.write(song, np.zeros(800), 8000)

        output = trim.trim_directory({'input_directory': source, 'start_sec': 0, 'end_sec': 0.05})

        self.assertEqual(sf.info(song).frames, 800)
        self.assertEqual(output, os.path.join('tests', os.path.splitdrive(source)[1].lstrip(os.sep)))
        self.assertEqual(sf.info(os.path.join(output, 'song', 'vocals.wav')).frames, 400)

    def test_absolute_and_parent_paths_stay_under_prefix(self):
        source = os.path.join(self.root, 'data', 'set')
        relative = os.path.join(os.pardir, os.pardir, 'data', 'set')
        for module, source_arg, output_arg, prefix in SCRIPTS:
            for path in (source, source + os.sep, relative, relative + os.sep,
                         os.path.join('sub', os.pardir, relative)):
                with self.subTest(script=module.__name__, path=path):
                    output = self.default_output(module, source_arg, output_arg, path)
                    self.assertEqual(output, os.path.join(prefix, os.path.splitdrive(source)[1].lstrip(os.sep)))

    def test_relative_paths_are_mirrored(self):
        for module, source_arg, output_arg, prefix in SCRIPTS:
            for path in ('set', os.path.join('data', 'set')):
                with self.subTest(script=module.__name__, path=path):
                    output = self.default_output(module, source_arg, output_arg, path)
                    self.assertEqual(output, os.path.join(prefix, path))

    def test_windows_paths_stay_under_prefix(self):
        windows_os = SimpleNamespace(path=ntpath, sep=ntpath.sep, pardir=ntpath.pardir, makedirs=Mock())
        for module, source_arg, output_arg, prefix in SCRIPTS:
            for path in (r'C:\data\set', 'C:/data/set', r'C:data\set', r'\data\set',
                         r'\\server\share\data\set'):
                with self.subTest(script=module.__name__, path=path), patch.object(module, 'os', windows_os):
                    output = self.default_output(module, source_arg, output_arg, path)
                    # 'C:data' is relative to the current directory of the drive
                    tail = ntpath.splitdrive(ntpath.abspath(path))[1].lstrip(ntpath.sep)
                    self.assertEqual(output, ntpath.join(prefix, tail))


if __name__ == '__main__':
    unittest.main()
