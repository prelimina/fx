# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Spray: fine droplets where the liquid is thrown apart.

FLIP cannot resolve water finer than a cell: the surface mesher wraps stray
particles in smooth cell-sized blobs. With spray on, a bake picks the
particles that have few neighbours and are in free fall (a thin film on a
floor has few neighbours too), leaves their blobs out of the surface, and
playback breaks each one into a cluster of small droplets.

Pure numpy, solver coordinates (metres); no ``bpy``.
"""

from __future__ import annotations

import numpy as np

# Particles in the 3x3x3 cells around a particle; undisturbed liquid has 216
# (8 per cell). At or below FULL a particle is all spray, from NONE on it is
# all surface, and in between its droplets shrink, so nothing pops.
NEIGHBOURS_FULL = 8
NEIGHBOURS_NONE = 32
# How far, relative to gravity, a particle's acceleration over the last frame
# may be from free fall: all spray up to the first, none from the second.
FALL_FULL = 0.25
FALL_NONE = 0.75
# Once spray, a particle stays spray until it joins water (NEIGHBOURS_NONE) or
# has not fallen freely for this long. A drop that bumps into something fails
# the test for a frame or two and falls on (95% of cases in a MARIN dam
# break); one that keeps failing has come to rest.
HOLD_SECONDS = 0.09
# Detached pieces beyond these are not looked into: triangles, and triangles
# times particles in the bounding box, which is what a look costs. A clump at
# the neighbour limit (32 particles) has some 500 triangles.
_PIECE_MAX_TRIANGLES = 4000
_PIECE_MAX_COST = 200_000
_SAUCER_REACH_CELLS = 0.6
DROPLETS = 16  # per particle
DROPLET_SPREAD_CELLS = 0.8  # standard deviation of their distance
# Droplets hold this share of the particle's water; the rest is mist too fine
# to draw. All of it gave beads rather than spray.
DROPLET_VOLUME_SHARE = 0.3
DROPLET_SIZE_SIGMA = 0.6  # of the log-normal radius distribution
# The neighbour grid wraps around beyond this many cells per axis, which
# bounds its memory; at worst two far-apart sprays hide each other.
_GRID_LIMIT = 256

# One record per spray particle in the cache. ``fall`` is how freely it has
# fallen at best (0..1), ``unfallen`` the seconds since it last did: what a
# resumed bake needs to go on (see Selector).
RECORD = np.dtype([("position", "<f4", 3), ("velocity", "<f4", 3), ("id", "<u8"), ("amount", "<f4"),
                   ("fall", "<f4"), ("unfallen", "<f4")])
RECORD_1 = np.dtype(RECORD.descr[:4])  # of older caches


def neighbour_counts(positions: np.ndarray, spacing: float) -> np.ndarray:
    """Particles (itself included) in the 27 cells around each particle."""
    if not len(positions):
        return np.zeros(0, np.int32)
    cells = np.floor(positions / np.float32(spacing)).astype(np.int32)
    cells -= cells.min(axis=0)
    # Two empty cells between the far side and the near one it wraps to.
    dims = np.minimum(cells.max(axis=0) + 3, _GRID_LIMIT)
    if (dims == _GRID_LIMIT).any():
        cells %= dims
    flat = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    grid = np.bincount(flat, minlength=int(dims.prod())).reshape(dims).astype(np.int32)
    for axis in range(3):
        grid = grid + np.roll(grid, 1, axis) + np.roll(grid, -1, axis)
    return grid.ravel()[flat]


class Selector:
    """Picks the spray of one frame after another."""

    def __init__(self, spacing: float, gravity):
        self.spacing = spacing
        self.gravity = np.asarray(gravity, np.float32)
        # Last frame's velocity per particle id (ids count up from 0), NaN for
        # particles born since.
        self._velocity = np.empty((0, 3), np.float32)
        # RECORD's fall and unfallen per id; 0 for all but spray.
        self._fall = np.empty((0, 2), np.float32)

    def remember(self, velocities, ids, records=()) -> None:
        """The state one frame before the next ``select``: call it with the
        starting state, and after a resume with that frame's records too."""
        size = int(ids.max()) + 1 if len(ids) else 0
        self._velocity = np.full((size, 3), np.nan, np.float32)
        self._velocity[ids] = velocities
        self._fall = np.zeros((size, 2), np.float32)
        if len(records):
            self._fall[records["id"], 0] = records["fall"]
            self._fall[records["id"], 1] = records["unfallen"]

    def select(self, positions, velocities, ids, frame_seconds: float) -> np.ndarray:
        """``RECORD`` array of the particles that are spray."""
        counts = neighbour_counts(positions, self.spacing)
        keep = np.flatnonzero(counts < NEIGHBOURS_NONE)
        amount = np.minimum((NEIGHBOURS_NONE - counts[keep]) / (NEIGHBOURS_NONE - NEIGHBOURS_FULL), 1.0)
        fall, unfallen = np.zeros((2, len(keep)), np.float32)
        g = float(np.linalg.norm(self.gravity))
        if g > 0.0 and frame_seconds > 0.0:
            before = np.full((len(keep), 3), np.nan, np.float32)
            known = ids[keep] < len(self._velocity)
            before[known] = self._velocity[ids[keep][known]]
            off = np.linalg.norm((velocities[keep] - before) / frame_seconds - self.gravity, axis=1) / g
            # NaN, a newborn, is no spray yet.
            now = np.nan_to_num(np.clip((FALL_NONE - off) / (FALL_NONE - FALL_FULL), 0.0, 1.0))
            fall[known], unfallen[known] = self._fall[ids[keep][known]].T
            fall = np.maximum(fall, now)
            unfallen = np.where(now > 0.0, 0.0, unfallen + frame_seconds).astype(np.float32)
            # At least one frame, however long frames are.
            fall[unfallen > max(HOLD_SECONDS, 1.5 * frame_seconds)] = 0.0
            amount *= fall
        chosen = amount > 0.0
        keep, amount, fall, unfallen = keep[chosen], amount[chosen], fall[chosen], unfallen[chosen]
        out = np.empty(len(keep), RECORD)
        out["position"], out["velocity"], out["id"] = positions[keep], velocities[keep], ids[keep]
        out["amount"], out["fall"], out["unfallen"] = amount, fall, unfallen
        self.remember(velocities, ids, out)
        return out


def components(triangles: np.ndarray, vertex_count: int) -> np.ndarray:
    """Per vertex the smallest vertex index of its connected piece."""
    label = np.arange(vertex_count)
    active = triangles
    while len(active):
        roots = label[active]
        lowest = roots.min(axis=1)
        parent = np.arange(vertex_count)
        for corner in range(3):
            np.minimum.at(parent, roots[:, corner], lowest)
        while True:  # follow chains of labels to their ends
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
        label = parent[label]
        # Corners that share a label share it for good.
        roots = parent[roots]
        active = active[(roots[:, 0] != roots[:, 1]) | (roots[:, 0] != roots[:, 2])]
    return label


def _inside(points: np.ndarray, corners: np.ndarray, pair_point, pair_first, pair_count):
    """For each pair k: is ``points[pair_point[k]]`` inside the closed surface
    made of triangles ``corners[pair_first[k]:][:pair_count[k]]``? Counts the
    triangles a ray along +z crosses."""
    pair = np.repeat(np.arange(len(pair_point)), pair_count)
    start = np.repeat(pair_first - np.cumsum(pair_count) + pair_count, pair_count)
    tri = corners[start + np.arange(len(pair))]
    q = points[pair_point[pair]]
    x, y = tri[..., 0] - q[:, None, 0], tri[..., 1] - q[:, None, 1]
    # Signed areas seen from the ray; the ray hits when all have one sign.
    w0 = x[:, 1] * y[:, 2] - x[:, 2] * y[:, 1]
    w1 = x[:, 2] * y[:, 0] - x[:, 0] * y[:, 2]
    w2 = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    hit = ((w0 >= 0) & (w1 >= 0) & (w2 >= 0)) | ((w0 < 0) & (w1 < 0) & (w2 < 0))
    total = w0 + w1 + w2
    hit &= total != 0
    z = (w0 * tri[:, 0, 2] + w1 * tri[:, 1, 2] + w2 * tri[:, 2, 2])[hit] / total[hit]
    above = z > q[hit, 2]
    return np.bincount(pair[hit][above], minlength=len(pair_point)) % 2 == 1


def replace_blobs(positions, indices, velocities, records, particles, ids, spacing: float):
    """(positions, indices, velocities, records): the surface without its
    detached pieces that hold nothing but spray, and ``records`` with those
    pieces' particles at full amount, since droplets are now all that shows
    of them. ``particles`` and ``ids`` are the whole liquid.

    Decided by the particles inside, not by a piece's volume: the mesher
    draws small clumps at 2-5 times the volume of their water."""
    unchanged = positions, indices, velocities, records
    if not len(records):
        return unchanged
    triangles = np.asarray(indices, np.int64).reshape(-1, 3)
    if not len(triangles):
        return unchanged
    label = components(triangles, len(positions))
    piece = label[triangles[:, 0]]
    size = np.bincount(piece, minlength=len(positions))
    # Spray clumps have few triangles; the main surface has nearly all.
    small = np.flatnonzero(size[piece] <= _PIECE_MAX_TRIANGLES)
    if not len(small):
        return unchanged
    small = small[np.argsort(piece[small], kind="stable")]
    roots, first, count = np.unique(piece[small], return_index=True, return_counts=True)
    corners = positions[triangles[small]].astype(np.float64)

    # Pair particles with the pieces whose bounding box they are in, by cell.
    inverse = 1.0 / spacing
    lower = np.floor(np.minimum.reduceat(corners.min(axis=1), first) * inverse).astype(np.int64)
    upper = np.floor(np.maximum.reduceat(corners.max(axis=1), first) * inverse).astype(np.int64)
    origin = lower.min(axis=0)
    dims = upper.max(axis=0) - origin + 1
    spans = upper - lower + 1
    per_piece = spans.prod(axis=1)
    owner = np.repeat(np.arange(len(roots)), per_piece)
    step = np.arange(len(owner)) - np.repeat(np.cumsum(per_piece) - per_piece, per_piece)
    span = spans[owner]
    cell = np.stack([step // (span[:, 1] * span[:, 2]), step // span[:, 2] % span[:, 1], step % span[:, 2]],
                    axis=1) + lower[owner] - origin
    keys = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    order = np.argsort(keys, kind="stable")
    keys, owner = keys[order], owner[order]
    at = np.floor(particles * np.float32(inverse)).astype(np.int32) - origin.astype(np.int32)
    near = np.flatnonzero(((at >= 0) & (at < dims)).all(axis=1))
    at = at[near].astype(np.int64)
    particle_keys = (at[:, 0] * dims[1] + at[:, 1]) * dims[2] + at[:, 2]
    begin, end = np.searchsorted(keys, particle_keys), np.searchsorted(keys, particle_keys, "right")
    pairs = end - begin
    pair_particle = np.repeat(near, pairs)
    offset = np.arange(len(pair_particle)) - np.repeat(np.cumsum(pairs) - pairs, pairs)
    pair_piece = owner[np.repeat(begin, pairs) + offset]
    # A lone particle is finer than the mesher's sampling: it often gets a flat
    # saucer about a quarter cell beside it. Such a piece holds the particles
    # around its centre.
    box_low, box_high = np.minimum.reduceat(corners.min(axis=1), first), np.maximum.reduceat(corners.max(axis=1), first)
    point = particles[pair_particle]
    beside = (np.linalg.norm(point - 0.5 * (box_low + box_high)[pair_piece], axis=1)
              < _SAUCER_REACH_CELLS * spacing)
    beside_particle, beside_piece = pair_particle[beside], pair_piece[beside]
    # The cells reach past the box itself.
    fits = ((point >= box_low[pair_piece]) & (point <= box_high[pair_piece])).all(axis=1)
    pair_particle, pair_piece = pair_particle[fits], pair_piece[fits]
    looked = np.bincount(pair_piece, minlength=len(roots)) * count <= _PIECE_MAX_COST
    fits = looked[pair_piece]
    pair_particle, pair_piece = pair_particle[fits], pair_piece[fits]
    inside = _inside(particles.astype(np.float64), corners, pair_particle, first[pair_piece], count[pair_piece])
    pair_particle, pair_piece = pair_particle[inside], pair_piece[inside]
    empty = looked & (np.bincount(pair_piece, minlength=len(roots)) == 0)
    pair_particle = np.concatenate([pair_particle, beside_particle[empty[beside_piece]]])
    pair_piece = np.concatenate([pair_piece, beside_piece[empty[beside_piece]]])

    by_id = np.argsort(records["id"])
    slot = np.minimum(np.searchsorted(records["id"], ids[pair_particle], sorter=by_id), len(records) - 1)
    record = by_id[slot]
    is_spray = records["id"][record] == ids[pair_particle]
    held = np.bincount(pair_piece, minlength=len(roots))
    water = np.bincount(pair_piece[~is_spray], minlength=len(roots))
    # Relative to one corner of the piece, against round-off far from 0. A
    # negative volume is a bubble in the liquid.
    local = corners - np.repeat(corners[first, 0], count, axis=0)[:, None]
    volume = np.add.reduceat(np.einsum("ij,ij->i", local[:, 0], np.cross(local[:, 1], local[:, 2])), first)
    gone = (held > 0) & (water == 0) & (volume > 0.0)
    if not gone.any():
        return unchanged

    records = records.copy()
    records["amount"][record[is_spray & gone[pair_piece]]] = 1.0
    dropped = np.zeros(len(positions), bool)
    dropped[roots[gone]] = True
    keep = ~dropped[label]
    renumber = np.cumsum(keep) - 1
    kept = renumber[triangles[keep[triangles[:, 0]]]].astype(np.uint32).ravel()
    return positions[keep], kept, velocities[keep] if len(velocities) else velocities, records


def _hash01(ids: np.ndarray, stream: int) -> np.ndarray:
    """Uniform (0, 1) numbers that depend only on ``ids`` and ``stream``."""
    with np.errstate(over="ignore"):
        x = ids + np.uint64(stream + 1) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0 ** 53


def _normal(ids: np.ndarray, stream: int) -> np.ndarray:
    return (np.sqrt(-2.0 * np.log(_hash01(ids, stream)))
            * np.cos(2.0 * np.pi * _hash01(ids, stream + 1)))


def droplets(records: np.ndarray, spacing: float):
    """(centres, radii, velocities) of the droplets of ``records``. Sizes and
    offsets hang on the particle's id, so a droplet keeps its place and size
    from frame to frame."""
    n = len(records)
    with np.errstate(over="ignore"):
        ids = (records["id"][:, None] * np.uint64(DROPLETS)
               + np.arange(DROPLETS, dtype=np.uint64)).ravel()
    radii = np.exp(DROPLET_SIZE_SIGMA * _normal(ids, 0)).reshape(n, DROPLETS)
    water = DROPLET_VOLUME_SHARE * spacing ** 3 / 8.0
    radii *= np.cbrt(water / (4.0 / 3.0 * np.pi) / (radii ** 3).sum(axis=1, keepdims=True))
    radii *= records["amount"][:, None]
    offsets = np.stack([_normal(ids, 2 + 2 * axis) for axis in range(3)], axis=1)
    offsets *= DROPLET_SPREAD_CELLS * spacing / np.sqrt(3.0)
    centres = np.repeat(records["position"], DROPLETS, axis=0) + offsets
    return (centres.astype(np.float32), radii.ravel().astype(np.float32),
            np.repeat(records["velocity"], DROPLETS, axis=0))


# Corners of a unit-area equilateral triangle about the origin.
_TRIANGLE = np.array([(np.cos(a), np.sin(a), 0.0) for a in np.radians((90.0, 210.0, 330.0))]) \
    * np.sqrt(4.0 / (3.0 * np.sqrt(3.0)))


def droplet_triangles(centres, radii, velocities):
    """(positions, indices, velocities) of one small triangle per droplet,
    centred on it, of area radius^2. Geometry nodes turn each into a sphere.
    A mesh, because Alembic keeps no per-point radius."""
    corners = centres[:, None] + radii[:, None, None] * _TRIANGLE[None].astype(np.float32)
    return (corners.reshape(-1, 3), np.arange(3 * len(centres), dtype=np.uint32),
            np.repeat(velocities, 3, axis=0))
