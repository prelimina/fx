"""Pure-Python tests for liquidizer/cache_io.py (no bpy needed).

Run from the repo root:  python3 -m pytest tests/test_cache_io.py -q
"""

import os
import sys
import tempfile
import threading
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "liquidizer"))
import cache_io  # noqa: E402


class TestCacheIo(unittest.TestCase):
    def test_frame_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "frame_000002.bin")
            cache_io.write_frame(
                path, 2,
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                [(0.0, 0.0, 1.0)] * 3,
                [0, 1, 2],
            )
            mesh = cache_io.read_frame(path)
            self.assertEqual(mesh.frame, 2)
            self.assertEqual(mesh.positions.tolist(), [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            self.assertEqual(mesh.normals.tolist(), [[0.0, 0.0, 1.0]] * 3)
            self.assertEqual(mesh.indices.tolist(), [0, 1, 2])
            self.assertEqual((mesh.positions.dtype, mesh.indices.dtype), (np.float32, np.uint32))

    def test_empty_frame(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "frame_000001.bin")
            cache_io.write_frame(path, 1, [], [], [])
            mesh = cache_io.read_frame(path)
            self.assertEqual((mesh.positions.shape, mesh.normals.shape, mesh.indices.shape),
                             ((0, 3), (0, 3), (0,)))

    def test_frame_without_normals(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "frame_000001.bin")
            cache_io.write_frame(path, 1, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [0, 1, 2])
            mesh = cache_io.read_frame(path)
            self.assertEqual(mesh.normals.shape, (0, 3))
            self.assertEqual(mesh.indices.tolist(), [0, 1, 2])

    def test_array_input_round_trip(self):
        # The bake path hands over (n, 3) float32 arrays and uint32 indices.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "frame_000003.bin")
            pos = np.random.default_rng(1).random((50, 3), dtype=np.float32)
            idx = np.arange(48, dtype=np.uint32)
            cache_io.write_frame(path, 3, pos, pos, idx)
            mesh = cache_io.read_frame(path)
            np.testing.assert_array_equal(mesh.positions, pos)
            np.testing.assert_array_equal(mesh.normals, pos)
            np.testing.assert_array_equal(mesh.indices, idx)

    def test_truncated_frame_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "frame_000001.bin")
            cache_io.write_frame(path, 1, [(0.0, 0.0, 0.0)] * 3, [], [0, 1, 2])
            data = open(path, "rb").read()
            open(path, "wb").write(data[:-4])
            with self.assertRaises(ValueError):
                cache_io.read_frame(path)

    def test_index_out_of_range_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                cache_io.write_frame(os.path.join(d, "x.bin"), 1, [(0, 0, 0)] * 3, [], [0, 1, 3])

    def test_bad_magic_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.bin")
            open(path, "wb").write(b"NOTAPREL" + b"\x00" * 12)
            with self.assertRaises(ValueError):
                cache_io.read_frame(path)

    def test_non_triangular_indices_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                cache_io.write_frame(os.path.join(d, "x.bin"), 1,
                                     [(0, 0, 0)] * 3, [(0, 0, 1)] * 3, [0, 1])

    def test_negative_frame_and_invalid_readback_indices(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "negative.bin")
            cache_io.write_frame(path, -2, [(0, 0, 0)] * 3, [], [0, 1, 2])
            self.assertEqual(cache_io.read_frame(path).frame, -2)
            with open(path, "r+b") as fh:
                fh.seek(-4, os.SEEK_END)
                fh.write(b"\x03\x00\x00\x00")
            with self.assertRaisesRegex(ValueError, "index out of range"):
                cache_io.read_frame(path)

    def test_velocities_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v.bin")
            vel = [(1.0, -2.0, 0.5), (0.0, 0.0, 0.0), (3.0, 1.0, -1.0)]
            cache_io.write_frame(path, 4, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 1)] * 3,
                                 [0, 1, 2], velocities=vel)
            mesh = cache_io.read_frame(path)
            self.assertEqual(mesh.velocities.tolist(), [list(v) for v in vel])
            self.assertEqual(mesh.indices.tolist(), [0, 1, 2])
            self.assertEqual(mesh.normals.shape, (3, 3))
            with self.assertRaisesRegex(ValueError, "velocities"):
                cache_io.write_frame(path, 4, [(0, 0, 0)] * 3, [], [0, 1, 2], velocities=vel[:2])

    def test_files_without_velocities_still_read(self):
        """Caches baked before velocities existed carry no velocity flag."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.bin")
            cache_io.write_frame(path, 1, [(0, 0, 0)] * 3, [(0, 0, 1)] * 3, [0, 1, 2])
            mesh = cache_io.read_frame(path)
            self.assertEqual(mesh.velocities.shape, (0, 3))
            with open(path, "rb") as fh:
                flags = cache_io._HEADER.unpack(fh.read(cache_io._HEADER.size))[4]
            self.assertEqual(flags, cache_io.FLAG_HAS_NORMALS)

    def test_meta_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = cache_io.write_meta(d, {"version": 1, "frames": [{"frame": 1}]})
            self.assertEqual(cache_io.read_meta(path)["frames"][0]["frame"], 1)

    def test_meta_rewrite_while_the_ui_reads_it(self):
        """The bake thread rewrites the index while panel redraws read it;
        Windows refuses overlapping renames and opens."""
        with tempfile.TemporaryDirectory() as d:
            path = cache_io.write_meta(d, {"frames": []})
            errors, stop = [], threading.Event()

            def read():
                while not stop.is_set():
                    try:
                        cache_io.read_meta(path)
                    except Exception as exc:  # noqa: BLE001 - reported below
                        errors.append(exc)

            reader = threading.Thread(target=read)
            reader.start()
            try:
                for _ in range(300):
                    cache_io.write_meta(d, {"frames": []})
            finally:
                stop.set()
                reader.join()
            self.assertEqual(errors, [])

    def test_replace_and_remove_wait_for_an_open_file(self):
        with tempfile.TemporaryDirectory() as d:
            source, target = os.path.join(d, "a"), os.path.join(d, "b")
            for path in (source, target):
                with open(path, "w") as fh:
                    fh.write(path)
            for operation in (lambda: cache_io.replace_file(source, target),
                              lambda: cache_io.remove_file(target)):
                held = open(target, "rb")
                timer = threading.Timer(0.1, held.close)
                timer.start()
                operation()
                timer.join()
            self.assertEqual(os.listdir(d), [])


if __name__ == "__main__":
    unittest.main()
