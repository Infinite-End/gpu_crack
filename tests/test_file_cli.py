"""End-to-end coverage for the lightweight help path and file utilities."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'skill' / 'scripts' / 'ctf.py'
BLOCK = 1 << 20


class ToolkitCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.cache = self.folder / 'py-cache.json'
        self.env = dict(os.environ, CTF_PYTHON='', CTF_TOOLKIT_DIR=str(ROOT),
                        CTF_PY_CACHE=str(self.cache), PYTHONIOENCODING='utf-8')

    def cli(self, *args, rc=0):
        proc = subprocess.run([sys.executable, '-X', 'utf8', CLI, *args], env=self.env,
                              capture_output=True, encoding='utf-8', timeout=20)
        self.assertEqual(rc, proc.returncode, proc.stderr)
        self.assertNotIn('Traceback', proc.stderr)
        return proc.stdout

    def test_builtin_help(self):
        for name, script in [('bench', 'gpu_crack'), ('crc32', 'ctf_tools'),
                             ('encode', 'ctf_ext'), ('imgdiff', 'ctf_misc')]:
            with self.subTest(command=name):
                text = self.cli('help', name)
                self.assertIn(f'{script}.py {name}', text)
                self.assertEqual(text, self.cli(name, '--help'))
        self.assertFalse(self.cache.exists())

    def test_hash_algorithms_and_status(self):
        path = self.folder / '你好 world.bin'
        for data, algo in [(b'', 'sha256'), (b'abc', 'sha512'), (b'A' * BLOCK + b'!', 'sha3_256')]:
            path.write_bytes(data)
            expected = hashlib.new(algo, data).hexdigest()
            result = json.loads(self.cli('filehash', path, '--algo', algo, '--expect', expected.upper(), '--json'))
            self.assertEqual(result, dict(algorithm=algo, bytes=len(data), digest=expected, match=True))
        path.write_bytes(b'abc')
        self.assertIsNone(json.loads(self.cli('filehash', path, '--json'))['match'])
        mismatch = self.cli('filehash', path, '--expect', '0' * 64, '--json', rc=1)
        self.assertFalse(json.loads(mismatch)['match'])
        self.cli('filehash', path, '--expect', 'z' * 64, rc=2)
        self.cli('filehash', self.folder, rc=2)
        self.assertFalse(self.cache.exists())

    def test_compare_offsets_and_status(self):
        left, right = self.folder / 'a.bin', self.folder / 'b.bin'
        block = b'A' * BLOCK
        for a, b, offset in [(b'', b'', None), (b'', b'!', 0), (block, block, None),
                             (block, block + b'!', BLOCK), (block + b'!', block, BLOCK),
                             (block + b'a1', block + b'a2', BLOCK + 1), (b'BA', b'A', 0)]:
            with self.subTest(offset=offset, sizes=(len(a), len(b))):
                left.write_bytes(a)
                right.write_bytes(b)
                result = json.loads(self.cli('bindiff', left, right, '--json', rc=int(offset is not None)))
                self.assertEqual(result, dict(equal=offset is None, first_difference=offset))
        self.cli('bindiff', left, self.folder / 'missing', rc=2)


if __name__ == '__main__':
    unittest.main()
