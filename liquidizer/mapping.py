# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure scene-to-setup mapping for the Liquidizer Blender addon.

No ``bpy`` import: inputs are plain dataclasses in Blender coordinates
(X right, Y forward, Z up, Blender units), outputs are an engine setup
dict in solver coordinates (X right, Y up, Z back: ``solver = (x, z, -y)``).
This keeps the mapping unit-testable with plain Python; the Blender layer
(``scene_io``) only collects objects and writes mesh files.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

Vec3 = tuple[float, float, float]


class MappingError(ValueError):
    """The scene cannot be mapped to a valid Liquidizer setup."""


def blender_to_solver(p: Vec3) -> Vec3:
    """Convert one point from Blender (Z-up) to solver (Y-up) axes."""
    x, y, z = p
    return (x, z, -y)


def solver_to_blender(p: Vec3) -> Vec3:
    """Inverse of :func:`blender_to_solver`: solver (x, y, z) -> Blender (x, -z, y)."""
    x, y, z = p
    return (x, -z, y)


Quat = tuple[float, float, float, float]  # (x, y, z, w)


def _quat_multiply(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_conjugate(q: Quat) -> Quat:
    return (-q[0], -q[1], -q[2], q[3])


def blender_quat_to_solver(q_wxyz: tuple[float, float, float, float]) -> Quat:
    """Convert a Blender quaternion (w, x, y, z) to solver (x, y, z, w).

    Conjugates by the Blender->solver axis rotation (about X by -90 deg),
    so a rotation about Blender Z becomes a rotation about solver Y.
    """
    axis_change: Quat = (-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
    q = (q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0])
    result = _quat_multiply(_quat_multiply(axis_change, q), _quat_conjugate(axis_change))
    norm = math.sqrt(sum(v * v for v in result))
    return tuple(v / norm for v in result)  # type: ignore[return-value]


def relative_rotation_keys(keys: list[tuple[float, Quat]], tol: float = 1e-9) -> list[tuple[float, Quat]]:
    """Absolute solver orientations (x, y, z, w) per time -> orientation
    change since the first key, ``q(t) * q(0)^-1`` (world rotations
    left-multiply the reference pose). Signs are kept continuous so linear
    slerp takes the short way between neighbouring keys. Returns [] when
    the orientation never changes."""
    if not keys:
        return []
    ref_inv = _quat_conjugate(keys[0][1])
    out: list[tuple[float, Quat]] = []
    prev: Quat = (0.0, 0.0, 0.0, 1.0)
    for t, q in keys:
        rel = _quat_multiply(q, ref_inv)
        norm = math.sqrt(sum(v * v for v in rel))
        rel = tuple(v / norm for v in rel)  # type: ignore[assignment]
        if sum(a * b for a, b in zip(rel, prev)) < 0:
            rel = tuple(-v for v in rel)  # type: ignore[assignment]
        out.append((t, rel))
        prev = rel
    if all(abs(q[3]) >= 1.0 - tol for _t, q in out):
        return []
    return out


def frame_time(frame: int, frame_start: int, fps: float, fps_base: float = 1.0) -> float:
    """Simulation seconds for a timeline frame: Blender's frame interval is
    ``fps_base / fps`` (``fps_base`` defaults to 1.0)."""
    return (frame - frame_start) * fps_base / fps


def blender_to_solver_bounds(lower: Vec3, upper: Vec3) -> tuple[Vec3, Vec3]:
    """Convert axis-aligned bounds, re-ordering axes so lower < upper."""
    corners = [
        blender_to_solver((x, y, z))
        for x in (lower[0], upper[0])
        for y in (lower[1], upper[1])
        for z in (lower[2], upper[2])
    ]
    return (
        tuple(min(c[i] for c in corners) for i in range(3)),
        tuple(max(c[i] for c in corners) for i in range(3)),
    )


@dataclass(frozen=True)
class FluidSpec:
    name: str
    lower: Vec3  # Blender units, world space
    upper: Vec3
    density: float = 1000.0  # kg/m^3
    viscosity: float = 0.001  # Pa*s, dynamic
    surface_tension: float = 0.0  # N/m
    velocity: Vec3 | None = None  # solver axes, m/s; None or zero = at rest


@dataclass(frozen=True)
class ColliderSpec:
    name: str
    lower: Vec3  # Blender units, world space
    upper: Vec3
    invert: bool = False  # True: solid is the inside of the mesh (e.g. a tank)
    mesh_path: str = ""  # path relative to the setup file, in solver coordinates
    # Pose relative to the exported (frame-start) pose, in solver axes and
    # Blender units (scaled to metres here). Empty when the collider is static.
    translation_keys: list[tuple[float, Vec3]] = field(default_factory=list)
    rotation_keys: list[tuple[float, Quat]] = field(default_factory=list)
    # Pivot of rotation_keys: the object origin at the exported pose, solver
    # axes, Blender units. Required with rotation keys (the solver default
    # is the world origin).
    rotation_center: Vec3 | None = None
    # A collider that changes shape: its complete world-space motion as vertex
    # positions (solver axes, metres) per key time, the first being the start
    # shape, with one triangle list. Replaces mesh_path and the rigid keys.
    deform_keys: list[tuple[float, list]] = field(default_factory=list)
    deform_indices: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class InletSpec:
    name: str
    lower: Vec3  # Blender units, world space
    upper: Vec3
    mesh_path: str = ""  # path relative to the setup file, in solver coordinates
    max_velocity: float = 0.5  # m/s, constant inflow speed
    direction: Vec3 | None = None  # solver axes; None: use the mesh normal
    flip_normals: bool = False
    # Liquid the inlet emits; single-phase FLIP has one liquid, so these
    # must match every fluid's (and every other inlet's) properties.
    density: float = 1000.0  # kg/m^3
    viscosity: float = 0.001  # Pa*s, dynamic
    surface_tension: float = 0.0  # N/m
    # Rigid motion relative to the exported (frame-start) pose, as for
    # colliders. Empty when the inlet is static.
    translation_keys: list[tuple[float, Vec3]] = field(default_factory=list)
    rotation_keys: list[tuple[float, Quat]] = field(default_factory=list)
    rotation_center: Vec3 | None = None


@dataclass(frozen=True)
class OutletSpec:
    name: str
    lower: Vec3  # Blender units, world space
    upper: Vec3
    mesh_path: str = ""  # path relative to the setup file, in solver coordinates
    mode: str = "disposal"  # "disposal", "prescribed_outflow" or "orifice"
    volume_rate: float = 0.001  # m^3/s, prescribed_outflow only
    # Orifice (mesh only): Torricelli outflow through a throat of
    # ``orifice_area`` against ``orifice_line_pressure`` [Pa, gauge].
    orifice_area: float = 0.0  # m^2
    orifice_discharge_coefficient: float = 0.61
    orifice_line_pressure: float = 0.0  # Pa
    # Finite-plane geometry, from the object's frame-start pose. Center and
    # half_extents are in Blender units; normal/tangent are unit vectors in
    # solver axes. Plane outlets carry disposal semantics only, and outlets
    # are static.
    geometry: str = "mesh"  # "mesh" or "plane"
    center: Vec3 | None = None
    normal: Vec3 | None = None
    tangent: Vec3 | None = None
    half_extents: tuple[float, float] | None = None


@dataclass(frozen=True)
class Settings:
    resolution_cells: int = 128  # cells along the longest edge of the tagged objects' bounds
    domain_margin: float = 0.0  # Blender units, added on every side before the cell margin
    # Cells of headroom around the tagged objects. Liquid that starts
    # against a domain face sticks to it (a wall, or an outlet that clamps
    # backflow): a block whose top was the domain's top hung from it
    # instead of falling. Counted in cells so it is unit-scale free.
    margin_cells: int = 3
    # Adaptive CFL step (without cfl the solver runs a fixed 0.01 s step).
    # The ceiling matters at onset: from rest the gravity bound allows a
    # whole frame per step, and liquid then starts falling a step late. On
    # the demo dam break 0.005 s kept the 0.0005 s result within 0.4 cm at
    # 223 steps/s, vs 504 for 0.002 and 172 (1.2 cm late) without a cap.
    dt_max: float | None = 0.005
    cfl: float = 0.4
    gravity: Vec3 = (0.0, 0.0, -9.81)  # m/s^2, Blender axes (scene gravity)
    # Domain faces (solver names) that are walls; the rest are open to the
    # atmosphere (liquid reaching them is removed).
    closed_faces: frozenset = frozenset()
    # Explicit simulated region from a Domain object: (lower, upper) in
    # Blender units, world axes. None: tagged objects' bounds + margin_cells.
    domain: tuple[Vec3, Vec3] | None = None
    duration_s: float = 1.0
    spray: bool = False  # the bake needs particle ids
    unit_scale: float = 1.0  # metres per Blender unit (scene.unit_settings.scale_length)


DOMAIN_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
OPEN_FACE_PREFIX = "liquidizer-open-"
# Blender box side -> solver face under solver = (x, z, -y): Blender -Y is
# solver +Z, Blender Z (up) is solver Y.
BLENDER_TO_SOLVER_FACE = {
    "x_min": "x_min", "x_max": "x_max",
    "y_min": "z_max", "y_max": "z_min",
    "z_min": "y_min", "z_max": "y_max",
}


def _open_domain_faces(faces=DOMAIN_FACES) -> list[dict]:
    """Six atmospheric domain faces: liquid that reaches the edge of the
    simulated region leaves the scene (0 Pa static outlet, particles
    removed), like an open scene in Blender. Containers (inverted
    colliders) still hold their liquid even when their walls lie on these
    faces. Backflow is clamped: liquid that touches a face cannot move
    away from it (with no margin a block whose top was the top face hung
    from it), which the ``margin_cells`` headroom prevents. Allowing
    backflow fixes that too but lets liquid in through the faces: on a
    floor-plate scene the liquid volume grew from 2.3 to 4.0 m^3.

    Not an unbounded domain: with nothing to stop it, liquid that falls off
    an object would be simulated forever (on a floor-plate test it spread to
    ~1M surface vertices within 2 s)."""
    return [{
        "name": f"{OPEN_FACE_PREFIX}{face}",
        "geometry": {"type": "domain_face", "face": face},
        "condition": {"type": "pressure", "pressure": 0.0, "pressure_mode": "static",
                      "backflow": {"mode": "clamp"}},
        "particles": {"mode": "remove"},
    } for face in faces]


@dataclass(frozen=True)
class GeneratedSetup:
    setup: dict
    domain_lower: Vec3
    domain_upper: Vec3
    spacing: float


def _check_finite(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise MappingError(f"{what} must be finite, got {value}")
    return value


def _check_bounds(lower: Vec3, upper: Vec3, what: str) -> None:
    for axis in range(3):
        if not (lower[axis] < upper[axis]):
            raise MappingError(f"{what} bounds must be strictly ordered on axis {axis}: {lower} vs {upper}")


def _sanitize_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "object"


def _unique_ids(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    ids = []
    for name in names:
        base = _sanitize_id(name)
        seen[base] = seen.get(base, 0) + 1
        ids.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return ids


PARTICLES_PER_CELL = 8  # FLIP's default 2 x 2 x 2 seeding
SOLVER_DEFAULT_MAX_PARTICLES = 1_000_000


def particle_ceiling(lower: Vec3, upper: Vec3, spacing: float) -> int:
    """flip.particles.max_particles: a hard ceiling, not an allocation.
    A completely full domain at 8 particles per cell, +25%, so that it never
    stops a scene; the engine may have a lower limit of its own."""
    cells = 1.0
    for lo, hi in zip(lower, upper):
        cells *= max(1.0, math.ceil((hi - lo) / spacing))
    return max(SOLVER_DEFAULT_MAX_PARTICLES, int(math.ceil(1.25 * PARTICLES_PER_CELL * cells)))


def domain_box(lower: Vec3, upper: Vec3, settings: "Settings") -> tuple[Vec3, Vec3, float]:
    """(lower, upper, spacing) of the simulated region in solver axes and
    metres. With a Domain object (``settings.domain``) that box is the
    region and spacing is its longest edge over ``resolution_cells``.
    Otherwise it comes from the tagged objects' Blender-space bounds:
    spacing is the longest edge of those bounds over ``resolution_cells``,
    then the region gets ``margin_cells`` of headroom on every side."""
    if settings.domain is not None:
        lo, hi = blender_to_solver_bounds(*settings.domain)
        lo = tuple(v * settings.unit_scale for v in lo)
        hi = tuple(v * settings.unit_scale for v in hi)
        spacing = max(hi[i] - lo[i] for i in range(3)) / settings.resolution_cells
        return lo, _whole_cells(lo, hi, spacing, settings), spacing
    lo, hi = blender_to_solver_bounds(lower, upper)
    lo, hi = _expand((lo, hi), settings.domain_margin)
    lo = tuple(v * settings.unit_scale for v in lo)
    hi = tuple(v * settings.unit_scale for v in hi)
    spacing = max(hi[i] - lo[i] for i in range(3)) / settings.resolution_cells
    lo, hi = _expand((lo, hi), settings.margin_cells * spacing)
    return lo, _whole_cells(lo, hi, spacing, settings), spacing


def _whole_cells(lo: Vec3, hi: Vec3, spacing: float, settings: "Settings") -> Vec3:
    """``hi`` with its open sides moved out to the next cell face (less than
    one cell; closed sides stay put). The grid starts at ``lo``. Conserving
    the liquid's volume needs open faces on cell faces."""
    out = []
    for axis, name in enumerate(("x_max", "y_max", "z_max")):
        cells = (hi[axis] - lo[axis]) / spacing
        if name not in settings.closed_faces:
            # 1e-4: float32 object bounds that already are whole cells.
            cells = math.ceil(cells - 1e-4)
            out.append(lo[axis] + cells * spacing)
        else:
            out.append(hi[axis])
    return tuple(out)


def _expand(bounds: tuple[Vec3, Vec3], margin: float) -> tuple[Vec3, Vec3]:
    return (
        tuple(bounds[0][i] - margin for i in range(3)),
        tuple(bounds[1][i] + margin for i in range(3)),
    )


def _motion_block(translation_keys, rotation_keys, rotation_center, settings, what: str):
    """Solver ``motion`` block from frame-relative keys, or None if static.
    Translation keys are in Blender units (scaled here); rotation keys are
    already solver quaternions; ``rotation_center`` is in Blender units."""
    if not translation_keys and not rotation_keys:
        return None
    if rotation_keys and rotation_center is None:
        raise MappingError(f"{what} has rotation keys but no rotation_center")
    keyframes: dict = {}
    if translation_keys:
        keyframes["translation"] = {
            "interpolation": "linear",
            "keys": [[t, *(v * settings.unit_scale for v in vec)]
                     for t, vec in sorted(translation_keys)],
        }
    if rotation_keys:
        keyframes["rotation"] = {
            "interpolation": "linear",
            "keys": [[t, *quat] for t, quat in sorted(rotation_keys)],
        }
    block: dict = {"keyframes": keyframes}
    if rotation_keys:
        block["reference"] = {
            "rotation_center": [v * settings.unit_scale for v in rotation_center],
        }
    return block


def deforming_body(collider: ColliderSpec) -> dict:
    """``mesh`` and ``motion`` of a collider that changes shape.

    The start shape is the base mesh and every later key an absolute morph
    target whose weight is a tent peaking at its own time, so the solver
    moves each vertex linearly between keys and gets the wall velocity from
    the weights' slopes. The mesh is inline because the solver's OBJ loader
    reorders vertices, which would scramble the targets."""
    keys = collider.deform_keys
    times = [t for t, _positions in keys]
    if len(keys) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise MappingError(f"collider '{collider.name}': deformation needs two or more increasing key times")
    if any(len(positions) != len(keys[0][1]) for _t, positions in keys):
        raise MappingError(f"collider '{collider.name}': deformation changes the vertex count")
    targets = []
    for i in range(1, len(keys)):
        weight = [[times[i - 1], 0.0], [times[i], 1.0]]
        if i + 1 < len(keys):
            weight.append([times[i + 1], 0.0])
        targets.append({
            "id": f"key-{i}", "relative": False, "positions": keys[i][1],
            "weight": {"type": "timeline", "interpolation": "linear",
                       "extrapolation": "hold", "keyframes": weight},
        })
    return {
        "mesh": {"positions": keys[0][1], "indices": collider.deform_indices},
        "motion": {"deformation": {"authority": "prescribed_morph", "morph_targets": targets}},
    }


def _unit(vec: Vec3) -> list[float]:
    length = math.sqrt(sum(v * v for v in vec))
    return [v / length for v in vec]


def _outlet_entry(outlet: OutletSpec, settings: Settings) -> dict:
    """One ``scene.outlets`` entry. Orifice uses only the torricelli law
    (the other laws need thermal flashing); line pressure is a constant."""
    if outlet.geometry == "plane":
        entry: dict = {
            "name": outlet.name,
            "geometry": {
                "type": "plane",
                "center": [v * settings.unit_scale for v in outlet.center],
                "normal": _unit(outlet.normal),
                "tangent": _unit(outlet.tangent),
                "half_extents": [v * settings.unit_scale for v in outlet.half_extents],
            },
            "condition": {"type": "none"},
            "particles": {"mode": "remove"},
        }
        return entry
    entry = {
        "name": outlet.name,
        "geometry": {"type": "mesh", "mesh": {"file": outlet.mesh_path}},
    }
    if outlet.mode == "disposal":
        entry["condition"] = {"type": "none"}
        entry["particles"] = {"mode": "remove"}
    elif outlet.mode == "prescribed_outflow":
        entry["condition"] = {"type": "prescribed_outflow",
                              "volume_rate": {"type": "constant",
                                              "value": outlet.volume_rate}}
    elif outlet.mode == "orifice":
        entry["condition"] = {
            "type": "orifice",
            "orifice": {
                "area": outlet.orifice_area,
                "discharge_coefficient": outlet.orifice_discharge_coefficient,
                "law": "torricelli",
                "flow": "outflow",
                "line_pressure": {"type": "constant",
                                  "value": outlet.orifice_line_pressure},
            },
        }
        entry["particles"] = {"mode": "remove"}
    return entry


def build_setup(
    fluids: list[FluidSpec],
    colliders: list[ColliderSpec],
    settings: Settings,
    *,
    fluid_mesh_paths: dict[str, str] | None = None,
    inlets: list[InletSpec] | None = None,
    outlets: list[OutletSpec] | None = None,
) -> GeneratedSetup:
    """Build a single-phase FLIP setup dict from Blender-side specs.

    Meshes are referenced by path only; the caller writes OBJ files whose
    vertices are already in solver coordinates. ``fluid_mesh_paths`` maps a
    fluid name to its mesh path relative to the setup file; a fluid without
    an entry is emitted as a solver ``box`` interface from its bounds.

    Each fluid becomes one initial interface (its closed interior is the
    initial liquid) with its own initial velocity. A scene may have no
    fluid when an inlet fills it. All fluids and inlets share one liquid.
    """
    inlets = inlets or []
    if not fluids and not inlets:
        raise MappingError("Tag at least one object as Fluid or Inlet")
    if settings.resolution_cells < 8:
        raise MappingError(f"resolution_cells must be >= 8, got {settings.resolution_cells}")
    if settings.margin_cells < 0:
        raise MappingError(f"margin_cells must be >= 0, got {settings.margin_cells}")
    if settings.domain_margin < 0:
        raise MappingError(f"domain_margin must be >= 0, got {settings.domain_margin}")
    if settings.unit_scale <= 0:
        raise MappingError(f"unit_scale must be > 0, got {settings.unit_scale}")
    _check_finite(settings.cfl, "cfl")
    if settings.cfl <= 0:
        raise MappingError("cfl must be > 0")
    if settings.dt_max is not None and not (math.isfinite(settings.dt_max) and settings.dt_max > 0):
        raise MappingError(f"dt_max must be > 0 when set, got {settings.dt_max}")
    for g in settings.gravity:
        _check_finite(g, "gravity")

    for fluid in fluids:
        _check_bounds(fluid.lower, fluid.upper, f"fluid '{fluid.name}'")
    for c in colliders:
        _check_bounds(c.lower, c.upper, f"collider '{c.name}'")
        if c.mesh_path or c.deform_keys:
            continue
        raise MappingError(f"collider '{c.name}' has no mesh_path")
    outlets = outlets or []
    for outlet in outlets:
        if any(outlet.lower[i] > outlet.upper[i] for i in range(3)):
            raise MappingError(f"outlet '{outlet.name}' bounds are unordered: {outlet.lower} vs {outlet.upper}")
        if outlet.name.startswith(OPEN_FACE_PREFIX):
            raise MappingError(f"outlet '{outlet.name}': names starting with "
                               f"'{OPEN_FACE_PREFIX}' are reserved for the open domain faces")
        if outlet.mode not in ("disposal", "prescribed_outflow", "orifice"):
            raise MappingError(f"outlet '{outlet.name}': unknown mode {outlet.mode!r}")
        if outlet.geometry == "plane":
            if outlet.mode != "disposal":
                raise MappingError(
                    f"outlet '{outlet.name}': plane outlets only support disposal mode")
            if (outlet.center is None or outlet.normal is None
                    or outlet.tangent is None or outlet.half_extents is None):
                raise MappingError(f"outlet '{outlet.name}': plane geometry is incomplete")
            if any(v <= 0 for v in outlet.half_extents):
                raise MappingError(f"outlet '{outlet.name}': half_extents must be > 0")
            if all(v == 0 for v in outlet.normal) or all(v == 0 for v in outlet.tangent):
                raise MappingError(f"outlet '{outlet.name}': plane normal/tangent must be nonzero")
        elif outlet.geometry == "mesh":
            if not outlet.mesh_path:
                raise MappingError(f"outlet '{outlet.name}' has no mesh_path")
            if outlet.mode == "prescribed_outflow" and outlet.volume_rate <= 0:
                raise MappingError(f"outlet '{outlet.name}': volume_rate must be > 0")
            if outlet.mode == "orifice":
                if outlet.orifice_area <= 0:
                    raise MappingError(f"outlet '{outlet.name}': orifice_area must be > 0")
                if not 0 < outlet.orifice_discharge_coefficient <= 1:
                    raise MappingError(
                        f"outlet '{outlet.name}': orifice_discharge_coefficient must be in (0, 1]")
        else:
            raise MappingError(f"outlet '{outlet.name}': unknown geometry {outlet.geometry!r}")
    for inlet in inlets:
        # Inlets are surface patches and may be flat (zero thickness).
        if any(inlet.lower[i] > inlet.upper[i] for i in range(3)):
            raise MappingError(f"inlet '{inlet.name}' bounds are unordered: {inlet.lower} vs {inlet.upper}")
        if not inlet.mesh_path:
            raise MappingError(f"inlet '{inlet.name}' has no mesh_path")
        if inlet.max_velocity <= 0:
            raise MappingError(f"inlet '{inlet.name}': max_velocity must be > 0")
        if inlet.direction is not None and all(v == 0 for v in inlet.direction):
            raise MappingError(f"inlet '{inlet.name}': direction must be nonzero")
    sources = [("fluid", f) for f in fluids] + [("inlet", i) for i in inlets]
    for role, src in sources:
        if src.density <= 0 or src.viscosity < 0 or src.surface_tension < 0:
            raise MappingError(f"{role} '{src.name}': density must be > 0, "
                               "viscosity and surface_tension >= 0")
    for fluid in fluids:
        if fluid.velocity is not None and any(not math.isfinite(v) for v in fluid.velocity):
            raise MappingError(f"fluid '{fluid.name}': velocity must be finite")
    # Single-phase FLIP has exactly one liquid: every source must agree.
    liquid_role, liquid = sources[0]
    for role, src in sources[1:]:
        if not all(math.isclose(getattr(src, k), getattr(liquid, k), rel_tol=1e-6, abs_tol=1e-12)
                   for k in ("density", "viscosity", "surface_tension")):
            raise MappingError(
                f"{role} '{src.name}' has different liquid properties than {liquid_role} "
                f"'{liquid.name}' (density, viscosity, surface tension); single-phase FLIP "
                "simulates one liquid, so set them equal")

    unknown = set(settings.closed_faces) - set(DOMAIN_FACES)
    if unknown:
        raise MappingError(f"unknown domain faces: {sorted(unknown)}")
    if settings.domain is not None:
        _check_bounds(*settings.domain, "domain")
        # Liquid sources and outlets must lie in the region; colliders may
        # extend past it (a floor larger than the domain is cut off).
        tol = 1e-6 * max(1.0, *(abs(v) for v in settings.domain[0] + settings.domain[1]))
        outside = [b.name for b in (*fluids, *inlets, *outlets)
                   if any(b.lower[i] < settings.domain[0][i] - tol or b.upper[i] > settings.domain[1][i] + tol
                          for i in range(3))]
        if outside:
            raise MappingError("outside the Domain object: " + ", ".join(outside)
                               + " (Fluid, Inlet and Outlet objects must lie inside it)")

    # Domain: union of all tagged objects, expanded by the margin, in metres.
    all_bounds = [*fluids, *colliders, *inlets, *outlets]  # type: ignore[assignment]
    lower = tuple(min(b.lower[i] for b in all_bounds) for i in range(3))  # type: ignore[attr-defined]
    upper = tuple(max(b.upper[i] for b in all_bounds) for i in range(3))  # type: ignore[attr-defined]
    domain_lower, domain_upper, spacing = domain_box(lower, upper, settings)

    fluid_mesh_paths = fluid_mesh_paths or {}
    interfaces = []
    velocity_rules = []
    for fluid, fluid_id in zip(fluids, _unique_ids([f.name for f in fluids])):
        if fluid.name in fluid_mesh_paths:
            interface = {
                "id": fluid_id,
                "name": fluid.name,
                "type": "mesh",
                "mesh": {"file": fluid_mesh_paths[fluid.name]},
            }
        else:
            lo, hi = blender_to_solver_bounds(fluid.lower, fluid.upper)
            interface = {
                "id": fluid_id,
                "name": fluid.name,
                "type": "box",
                "lower": [v * settings.unit_scale for v in lo],
                "upper": [v * settings.unit_scale for v in hi],
            }
        interfaces.append(interface)
        if fluid.velocity is not None and any(v != 0 for v in fluid.velocity):
            velocity_rules.append({"interface": fluid_id,
                                   "state": {"velocity": list(fluid.velocity)}})

    bodies = []
    for collider in colliders:
        entry: dict = {"name": collider.name}
        if collider.invert:
            entry["invert"] = True
        if collider.deform_keys:
            entry.update(deforming_body(collider))
            bodies.append(entry)
            continue
        entry["mesh"] = {"file": collider.mesh_path}
        motion = _motion_block(collider.translation_keys, collider.rotation_keys,
                               collider.rotation_center, settings, f"collider '{collider.name}'")
        if motion is not None:
            entry["motion"] = motion
        bodies.append(entry)

    setup: dict = {
        "version": "1.0.0",
        "solver": "flip",
        "domain": {
            "lower": list(domain_lower),
            "upper": list(domain_upper),
            "gravity": {"type": "constant",
                        # +0.0 drops -0.0; 6 digits drop float32 noise (9.8100004).
                        "value": [round(v, 6) + 0.0 for v in blender_to_solver(settings.gravity)]},
        },
        "time": {"cfl": settings.cfl, "duration": settings.duration_s,
                 **({"dt_max": settings.dt_max} if settings.dt_max is not None else {})},
        "discretization": {"spacing": spacing},
        **({"boundaries": [{"face": face, "type": "wall"} for face in DOMAIN_FACES
                           if face in settings.closed_faces]}
           if settings.closed_faces else {}),
        "scene": {
            "bodies": bodies,
            "inlets": [
                {
                    **({"motion": _motion_block(
                        inlet.translation_keys, inlet.rotation_keys,
                        inlet.rotation_center, settings, f"inlet '{inlet.name}'")}
                       if (inlet.translation_keys or inlet.rotation_keys) else {}),
                    "name": inlet.name,
                    "max_velocity": {"type": "constant", "value": inlet.max_velocity},
                    "geometry": {
                        "type": "mesh",
                        "mesh": {"file": inlet.mesh_path},
                        **({"direction": list(inlet.direction)} if inlet.direction else {}),
                        **({"flip_normals": True} if inlet.flip_normals else {}),
                    },
                }
                for inlet in inlets
            ],
            "outlets": [_outlet_entry(outlet, settings) for outlet in outlets]
            + _open_domain_faces([f for f in DOMAIN_FACES if f not in settings.closed_faces]),
            "initial_interfaces": interfaces,
        },
        "phases": {
            "fluid": {"density": liquid.density, "viscosity": liquid.viscosity},
        },
        "interactions": [{"surface_tension": liquid.surface_tension}],
        "flip": {"variant": "single_phase",
                 "particles": {"max_particles": particle_ceiling(domain_lower, domain_upper, spacing)},
                 **({"diagnostics": {"particle_identity": True}} if settings.spray else {}),
                 # Conserves the liquid's volume beside deforming walls too.
                 **({"density_projection": {"mode": "on"}}
                    if any(c.deform_keys for c in colliders) else {})},
        # Keep the liquid's faces against walls: a closed surface. Cut (the
        # solver default) it is an open sheet; refracting water needs a
        # closed volume to render, and the dam break's enclosed volume went
        # from 0.43 (open) to 3.49 m^3 (closed; the column is 3.36).
        "surface_mesh": {"cut_at_solid": False},
        "output": {"monitors_csv": False},
    }
    if velocity_rules:
        # Per-fluid initial velocity: a rule on each moving fluid's interface.
        setup["initial"] = {"interface_rules": velocity_rules}
    return GeneratedSetup(
        setup=setup,
        domain_lower=domain_lower,
        domain_upper=domain_upper,
        spacing=spacing,
    )


def write_obj(path: str, positions: list[Vec3], indices: list[int]) -> None:
    """Write a triangle OBJ (1-based indices) in solver coordinates."""
    if len(indices) % 3 != 0:
        raise MappingError(f"OBJ indices must be a multiple of 3, got {len(indices)}")
    if indices and (min(indices) < 0 or max(indices) >= len(positions)):
        raise MappingError("OBJ index out of range for positions")
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in positions]
    lines += [f"f {indices[i] + 1} {indices[i + 1] + 1} {indices[i + 2] + 1}"
              for i in range(0, len(indices), 3)]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
