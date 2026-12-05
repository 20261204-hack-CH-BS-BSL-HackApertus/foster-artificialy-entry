"""Offline restore regression tests using entirely fictional inputs."""

import hashlib
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from restore import assemble, publish, read_private


COORDINATES = {
    "ACCOUNT": "exampleaccountq",
    "CONTAINER": "example-evidence",
    "REGISTRY": "examplefixture.azurecr.io",
    "OUTPUT": "00000000-0000-4000-8000-000000000002",
    "SOURCE": "00000000-0000-4000-8000-000000000003",
    "JOB_NAME": "example-test-job",
}
WORKER = b'"""Fictional worker. No external services."""\n'
CONTRACT_KEYS = ("ACCOUNT", "CONTAINER", "REGISTRY", "OUTPUT", "SOURCE", "JOB_NAME")
BOOTSTRAP_KEYS = ("OUTPUT", "ACCOUNT", "CONTAINER")
COMBINED_KEYS = ("ACCOUNT", "CONTAINER", "SOURCE")


def assignments(keys, values):
    return "".join(f'{key} = "{values[key]}"\n' for key in keys).encode("ascii")


def reference_archive(worker, contract):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
        for name, data in (("__main__.py", worker), ("contract.py", contract)):
            member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.create_version = 20
            member.extract_version = 20
            member.external_attr = 0o100400 << 16
            member.compress_type = ZIP_STORED
            archive.writestr(member, data)
    return buffer.getvalue()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fixture(coordinates=None):
    values = COORDINATES if coordinates is None else coordinates
    markers = {key: f"@@FOSTER_PRIVATE_{key}@@" for key in COORDINATES}
    sources = {
        "worker.py": WORKER,
        "contract.py.tmpl": assignments(CONTRACT_KEYS, markers),
        "bootstrap.py.tmpl": assignments(BOOTSTRAP_KEYS, markers),
        "combined_run.py.tmpl": assignments(COMBINED_KEYS, markers),
    }
    contract = assignments(CONTRACT_KEYS, values)
    expected = {
        "__main__.py": WORKER,
        "contract.py": contract,
        "bootstrap.py": assignments(BOOTSTRAP_KEYS, values),
        "combined_run.py": assignments(COMBINED_KEYS, values),
        "worker.zip": reference_archive(WORKER, contract),
    }
    pins = {name: sha256(data) for name, data in {**sources, **expected}.items()}
    return sources, expected, pins


class AssemblyTests(unittest.TestCase):
    def test_archive_and_loose_files_match_independent_reference_bytes(self):
        sources, expected, pins = fixture()
        restored = assemble(sources, COORDINATES.copy(), pins)
        self.assertEqual(restored, expected)
        for data in restored.values():
            self.assertIsInstance(data, bytes)

    def test_altered_source_or_wrong_raw_digest_rejected(self):
        sources, expected, pins = fixture()
        for name in sources:
            with self.subTest(source=name), self.assertRaises(ValueError):
                assemble({**sources, name: sources[name] + b"# altered\n"}, COORDINATES, pins)
        for name in expected:
            with self.subTest(artifact=name), self.assertRaises(ValueError):
                assemble(sources, COORDINATES, {**pins, name: sha256(b"wrong artifact")})

    def test_each_template_requires_its_account_marker_even_if_bytes_match(self):
        marker = b"@@FOSTER_PRIVATE_ACCOUNT@@"
        account = COORDINATES["ACCOUNT"].encode("ascii")
        for source in ("contract.py.tmpl", "bootstrap.py.tmpl", "combined_run.py.tmpl"):
            with self.subTest(source=source):
                sources, _, pins = fixture()
                sources[source] = sources[source].replace(marker, account)
                pins[source] = sha256(sources[source])
                with self.assertRaises(ValueError):
                    assemble(sources, COORDINATES, pins)

    def test_coordinate_validation_even_with_matching_output_digests(self):
        invalid = (
            ("ACCOUNT", "MixedCase"),
            ("ACCOUNT", "aa"),
            ("ACCOUNT", "a" * 25),
            ("CONTAINER", "example/container"),
            ("REGISTRY", "examplefixture.azurecr.io/path"),
            ("OUTPUT", "00000000-0000-1000-8000-000000000002"),
            ("SOURCE", "00000000000040008000000000000003"),
            ("SOURCE", COORDINATES["OUTPUT"]),
            ("JOB_NAME", "example test job"),
        )
        for key, value in invalid:
            with self.subTest(key=key, value=value):
                coordinates = {**COORDINATES, key: value}
                sources, _, pins = fixture(coordinates)
                with self.assertRaises(ValueError):
                    assemble(sources, coordinates, pins)

    def test_input_name_sets_are_exact(self):
        sources, _, pins = fixture()
        for index, key, extra in (
            (0, "worker.py", b"# fictional\n"),
            (1, "ACCOUNT", "fictional"),
            (2, "worker.zip", sha256(b"fictional")),
        ):
            for change in ("missing", "unexpected"):
                with self.subTest(mapping=index, change=change):
                    arguments = [sources.copy(), COORDINATES.copy(), pins.copy()]
                    if change == "missing":
                        del arguments[index][key]
                    else:
                        arguments[index]["UNEXPECTED"] = extra
                    with self.assertRaises(ValueError):
                        assemble(*arguments)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name).resolve(strict=True)
        self.root = self.scratch / "workspace"
        self.root.mkdir(mode=0o700)
        self.output = self.root / "restored"

    def test_private_reader_preserves_bytes_and_enforces_size_limit(self):
        private = self.root / "private.json"
        private.touch(mode=0o600)
        original = bytes(range(256)) * 16
        private.write_bytes(original)
        self.assertEqual(read_private(self.root, private), original)
        private.write_bytes(original + b"x")
        with self.assertRaises((ValueError, OSError)):
            read_private(self.root, private)

    def test_private_reader_rejects_traversal_outside_files_and_symlinks(self):
        directory = self.root / "real"
        directory.mkdir()
        inside = directory / "private.json"
        outside = self.scratch / "outside.json"
        for path in (inside, outside):
            path.touch(mode=0o600)
            path.write_bytes(b"fictional")
        leaf = self.root / "leaf"
        leaf.symlink_to(inside)
        alias = self.root / "alias"
        alias.symlink_to(directory, target_is_directory=True)
        paths = (outside, leaf, alias / inside.name, directory / ".." / "real" / inside.name)
        for path in paths:
            with self.subTest(path=path), self.assertRaises((ValueError, OSError)):
                read_private(self.root, path)

    def test_private_reader_rejects_fifo_without_waiting_for_a_writer(self):
        fifo = self.root / "input.fifo"
        os.mkfifo(fifo, mode=0o600)
        # Bound a regression that opens a FIFO in blocking mode before validating its type.
        probe = (
            "from pathlib import Path\n"
            "import sys\n"
            "from restore import read_private\n"
            "try:\n"
            "    read_private(Path(sys.argv[1]), Path(sys.argv[2]))\n"
            "except (OSError, ValueError):\n"
            "    sys.exit(0)\n"
            "sys.exit(1)\n"
        )
        subprocess.run(
            [sys.executable, "-B", "-c", probe, str(self.root), str(fifo)],
            cwd=Path(__file__).resolve().parent,
            check=True,
            timeout=5,
        )

    def test_publish_creates_complete_private_directory_and_preserves_it(self):
        _, expected, _ = fixture()
        publish(self.root, self.output, expected)
        self.assertEqual(set(self.root.iterdir()), {self.output})
        self.assertEqual({p.name for p in self.output.iterdir()}, set(expected))
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode) & 0o077, 0)
        for name, data in expected.items():
            path = self.output / name
            self.assertTrue(stat.S_ISREG(path.lstat().st_mode))
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
        _, replacement, _ = fixture({**COORDINATES, "JOB_NAME": "example-second-job"})
        with self.assertRaises((ValueError, OSError)):
            publish(self.root, self.output, replacement)
        self.assertEqual({p.name: p.read_bytes() for p in self.output.iterdir()}, expected)
        self.assertEqual(set(self.root.iterdir()), {self.output})

    def test_publish_preserves_existing_empty_directory(self):
        _, artifacts, _ = fixture()
        self.output.mkdir()
        with self.assertRaises((ValueError, OSError)):
            publish(self.root, self.output, artifacts)
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(set(self.root.iterdir()), {self.output})

    def test_publish_refuses_symlinks_and_leaves_no_partial_output(self):
        _, artifacts, _ = fixture()
        outside = self.scratch / "outside"
        outside.mkdir()
        self.output.symlink_to(outside, target_is_directory=True)
        for path in (self.output, self.output / "nested"):
            with self.subTest(path=path), self.assertRaises((ValueError, OSError)):
                publish(self.root, path, artifacts)
        self.assertTrue(self.output.is_symlink())
        self.assertEqual(list(outside.iterdir()), [])
        self.assertEqual(set(self.root.iterdir()), {self.output})

    def test_two_publishers_leave_one_complete_result_and_no_staging_files(self):
        _, first, _ = fixture()
        _, second, _ = fixture({**COORDINATES, "JOB_NAME": "example-second-job"})
        barrier = threading.Barrier(2)

        def attempt(artifacts):
            barrier.wait(timeout=5)
            try:
                publish(self.root, self.output, artifacts)
            except (ValueError, OSError):
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            winners = list(pool.map(attempt, (first, second)))
        self.assertEqual(winners.count(True), 1)
        installed = {p.name: p.read_bytes() for p in self.output.iterdir()}
        self.assertEqual(installed, (first, second)[winners.index(True)])
        self.assertEqual(set(self.root.iterdir()), {self.output})


if __name__ == "__main__":
    unittest.main()
