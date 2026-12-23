"""Spray extraction (pure numpy, no Blender or GPU)."""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "liquidizer"))
import cache_io  # noqa: E402
import spray  # noqa: E402

H = 0.1
G = np.array([0.0, -9.81, 0.0], np.float32)
DT = 1 / 24


def octahedron(centre, radius, first=0):
    p = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], np.float32)
    t = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return p * radius + np.asarray(centre, np.float32), np.array(t, np.uint32) + first


def block(n):
    """n^3 cells of liquid at 8 particles per cell."""
    axis = (np.arange(2 * n) + 0.5) * H / 2
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)


class TestSelection(unittest.TestCase):
    def select(self, positions, acceleration):
        ids = np.arange(len(positions), dtype=np.uint64)
        before = np.full((len(positions), 3), 0.5, np.float32)
        selector = spray.Selector(H, G)
        selector.remember(before, ids)
        return selector.select(positions, before + np.asarray(acceleration, np.float32) * DT, ids, DT)

    def test_counts_match_brute_force_and_wrap(self):
        rng = np.random.default_rng(0)
        p = (rng.random((500, 3)) * 0.8 - 0.4).astype(np.float32)
        p = np.concatenate([p, p[:5] + np.float32([60.0, 0, 0])])  # past the wrapping grid
        cells = np.floor(p / np.float32(H)).astype(int)
        want = [(np.abs(cells - c).max(axis=1) <= 1).sum() for c in cells]
        got = spray.neighbour_counts(p, H)
        self.assertTrue((got >= want).all())  # wrapping may only add
        self.assertEqual(got[:500].tolist(), spray.neighbour_counts(p[:500], H).tolist()
                         if (got[:500] == want[:500]).all() else want[:500])

    def test_only_sparse_particles_in_free_fall(self):
        liquid = block(4)
        stray = np.float32([[2.0, 2.0, 2.0]])
        records = self.select(np.concatenate([liquid, stray]), G)
        self.assertEqual(records["id"].tolist(), [len(liquid)])
        self.assertEqual(records["amount"].tolist(), [1.0])
        # The same particle resting on something is no spray.
        self.assertEqual(len(self.select(stray, (0, 0, 0))), 0)
        self.assertEqual(len(self.select(stray, G * 0.9)), 1)

    def test_newborn_and_reordered_particles(self):
        selector = spray.Selector(H, G)
        rest = np.zeros((2, 3), np.float32)
        selector.remember(np.float32([[1, 0, 0], [0, 0, 2]]), np.array([7, 3], np.uint64))
        positions = np.float32([[0, 0, 0], [3, 0, 0], [6, 0, 0]])
        velocities = np.float32([[0, 0, 2], [1, 0, 0], [0, 0, 0]]) + G * DT
        records = selector.select(positions, velocities, np.array([3, 7, 9], np.uint64), DT)
        self.assertEqual(records["id"].tolist(), [3, 7])  # 9 was just born
        self.assertEqual(len(selector.select(positions[:0], rest[:0], np.zeros(0, np.uint64), DT)), 0)


    def track(self, accelerations, others=(), dt=DT, resume_at=None):
        """Amounts of one particle, frame by frame; ``others`` maps a frame to
        how many particles join it there."""
        ids = np.arange(41, dtype=np.uint64)
        v = np.zeros((41, 3), np.float32)
        far = np.stack([np.arange(41) * 1.0 + 5, np.zeros(41), np.zeros(41)], 1).astype(np.float32)
        selector, amounts, records = spray.Selector(H, G), [], ()
        selector.remember(v, ids)
        for frame, a in enumerate(accelerations):
            if frame == resume_at:
                selector = spray.Selector(H, G)
                selector.remember(v, ids, records)
            v = v + np.float32(a) * dt
            p = far.copy()
            p[:1 + dict(others).get(frame, 0)] = far[0]
            records = selector.select(p, v, ids, dt)
            mine = records[records["id"] == 0]
            amounts.append(float(mine["amount"][0]) if len(mine) else 0.0)
        return amounts

    def test_stays_spray_until_it_lands(self):
        fall, rest, hit = G, (0, 0, 0), (0, 200, 0)
        # Bumped in the air for up to two frames, and on.
        self.assertEqual(self.track([fall, hit, fall, hit, hit, fall]), [1.0] * 6)
        # Comes to rest: water from the third frame on, until it falls again.
        self.assertEqual(self.track([fall, rest, rest, rest, rest, fall]), [1, 1, 1, 0, 0, 1])
        # Never fell: never spray.
        self.assertEqual(self.track([rest, hit, rest]), [0, 0, 0])
        # Joining water ends it at once, and it takes a new fall to begin.
        self.assertEqual(self.track([fall, rest, rest, fall], {1: 40}), [1, 0, 0, 1])
        # The hold is a time, but at least a frame.
        self.assertEqual(self.track([fall] + [rest] * 7, dt=1 / 60), [1] * 6 + [0, 0])
        self.assertEqual(self.track([fall] + [rest] * 2, dt=1 / 8), [1, 1, 0])

    def test_hold_survives_a_resume(self):
        steps = [G, (0, 0, 0), (0, 0, 0), (0, 0, 0)]
        for frame in range(1, 4):
            self.assertEqual(self.track(steps, resume_at=frame), [1, 1, 1, 0])


class TestSurface(unittest.TestCase):
    def test_components(self):
        a, ta = octahedron((0, 0, 0), 1)
        b, tb = octahedron((5, 0, 0), 1, 6)
        self.assertEqual(spray.components(np.concatenate([tb, ta]).astype(np.int64), 12).tolist(),
                         [0] * 6 + [6] * 6)

    def test_only_pieces_of_pure_spray_go(self):
        body, t0 = octahedron((0, 0, 0), 1.0)
        clump, t1 = octahedron((3, 0, 0), 0.25, 6)  # 5 cells of volume
        mixed, t2 = octahedron((0, 0, 3), 0.25, 12)
        empty, t3 = octahedron((0, 3, 0), 0.08, 18)
        bubble, t4 = octahedron((0.1, 0, 0), 0.08, 24)
        positions = np.concatenate([body, clump, mixed, empty, bubble])
        indices = np.concatenate([t0, t1, t2, t3, t4[:, ::-1]]).ravel()
        particles = np.float32([(0.5, 0.1, 0.1),  # water in the body
                                (3.05, 0.02, 0.01), (2.95, 0.01, 0.03),  # spray in the clump
                                (0.03, 0.01, 3.02), (0.01, 0.05, 2.95),  # spray and water
                                (0.1, 0.01, 0.01),  # spray inside the bubble's shell
                                (3.24, 0.2, 0.2)])  # water in the clump's box, outside it
        ids = np.array([10, 4, 8, 6, 5, 7, 9], np.uint64)
        records = np.zeros(4, spray.RECORD)
        records["id"], records["amount"] = [8, 6, 4, 7], 0.25
        p, i, v, r = spray.replace_blobs(positions, indices, positions * 2, records, particles, ids, H)
        np.testing.assert_array_equal(p, np.concatenate([body, mixed, empty, bubble]))
        np.testing.assert_array_equal(v, p * 2)
        self.assertEqual((len(i), i.max()), (3 * 32, 23))
        np.testing.assert_array_equal(p[i[24:]], positions[indices[48:]])  # same shapes
        self.assertEqual(r["amount"].tolist(), [1.0, 0.25, 1.0, 0.25])  # 8 and 4 have no surface left
        self.assertEqual(records["amount"].tolist(), [0.25] * 4)

    def test_saucer_beside_its_particle(self):
        for amount, left in ((0.5, 6), (None, 12)):
            body, t0 = octahedron((0, 0, 0), 1.0)
            saucer, t1 = octahedron((0, 0, 0), 0.05, 6)
            saucer = saucer * np.float32([1, 0.2, 1]) + np.float32([3, 0, 0])
            particles = np.float32([(0.5, 0.1, 0.1), (3.0, 0.025, 0.0)])
            records = np.zeros(1, spray.RECORD)
            records["id"], records["amount"] = (2, amount) if amount else (99, 0.5)
            p, _i, _v, r = spray.replace_blobs(
                np.concatenate([body, saucer]), np.concatenate([t0, t1]).ravel(), np.zeros((0, 3)),
                records, particles, np.array([1, 2], np.uint64), H)
            self.assertEqual(len(p), left)
            self.assertEqual(r["amount"][0], 1.0 if amount else 0.5)

    def test_containment_matches_a_sphere(self):
        """Against the exact answer, on a finer shape than an octahedron."""
        p, t = octahedron((0, 0, 0), 1)
        for _ in range(3):
            corner = p[t]
            middle = [(corner[:, a] + corner[:, b]) / 2 for a, b in ((0, 1), (1, 2), (2, 0))]
            p = np.concatenate([corner[:, 0], middle[0], middle[2], middle[0], corner[:, 1], middle[1],
                                middle[2], middle[1], corner[:, 2], *middle])
            p = p.reshape(12, -1, 3).swapaxes(0, 1).reshape(-1, 3)
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            p, t = np.unique(p.round(6), axis=0, return_inverse=True)
            t = t.reshape(-1, 3)
        q = np.random.default_rng(3).random((2000, 3)) * 2.4 - 1.2
        r = np.linalg.norm(q, axis=1)
        q, r = q[abs(r - 1) > 0.03], r[abs(r - 1) > 0.03]
        n = len(q)
        got = spray._inside(q, p[t].astype(float), np.arange(n), np.zeros(n, int), np.full(n, len(t)))
        np.testing.assert_array_equal(got, r < 1)


class TestDroplets(unittest.TestCase):
    def records(self, ids):
        r = np.zeros(len(ids), spray.RECORD)
        r["id"], r["amount"] = ids, 1.0
        r["position"] = np.arange(3 * len(ids)).reshape(-1, 3)
        r["velocity"] = 1.0
        return r

    def test_stable_and_volume_conserving(self):
        r = self.records([5, 9, 2])
        centres, radii, velocities = spray.droplets(r, H)
        n = spray.DROPLETS
        self.assertEqual((len(centres), len(velocities)), (3 * n, 3 * n))
        water = (4 / 3 * np.pi * radii.astype(float) ** 3).reshape(3, n).sum(1)
        np.testing.assert_allclose(water, spray.DROPLET_VOLUME_SHARE * H ** 3 / 8, rtol=1e-5)
        # In another order, moved: the particle keeps its droplets.
        moved = r[::-1].copy()
        moved["position"] += 1
        c2, r2, _ = spray.droplets(moved, H)
        np.testing.assert_array_equal(r2[:n], radii[2 * n:])
        np.testing.assert_allclose(c2[:n] - 1, centres[2 * n:], atol=1e-5)
        self.assertFalse(np.array_equal(radii[:n], radii[n:2 * n]))

    def test_triangle_area_is_the_radius(self):
        centres, radii, velocities = spray.droplets(self.records([1, 2]), H)
        p, i, v = spray.droplet_triangles(centres * 0, radii, velocities)
        t = p[i.reshape(-1, 3)].astype(float)
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        np.testing.assert_allclose(np.sqrt(area), radii, rtol=1e-5)
        np.testing.assert_allclose(t.mean(axis=1), 0, atol=1e-9)
        self.assertEqual(v.shape, p.shape)

    def test_file_round_trip(self):
        r = self.records([2 ** 40, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, cache_io.spray_filename(3))
            for want in (r, r[:0]):
                cache_io.write_spray(path, want)
                np.testing.assert_array_equal(cache_io.read_spray(path), want)
            with open(path, "ab") as fh:
                fh.write(b"x")
            with self.assertRaises(ValueError):
                cache_io.read_spray(path)
            # Caches from before the hold still play.
            with open(path, "wb") as fh:
                fh.write(b"PRELSPR1" + (2).to_bytes(4, "little"))
                for x in r:
                    fh.write(x["position"].tobytes() + x["velocity"].tobytes() + x["id"].tobytes()
                             + x["amount"].tobytes())
            np.testing.assert_array_equal(cache_io.read_spray(path), r)


if __name__ == "__main__":
    unittest.main()
