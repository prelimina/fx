# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender-side collection: read tagged objects into ``mapping`` specs and
export evaluated meshes as solver-coordinate OBJ files. Requires ``bpy``."""

from __future__ import annotations

import math
import os
from urllib.parse import quote

import bpy
import numpy as np
from mathutils import Vector

from .properties import apply_role_display
from .mapping import (
    BLENDER_TO_SOLVER_FACE, ColliderSpec, FluidSpec, InletSpec, MappingError, OutletSpec,
    blender_quat_to_solver, blender_to_solver, frame_time,
    relative_rotation_keys, write_obj,
)


def _world_bounds(obj: bpy.types.Object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if not obj.bound_box:
        raise MappingError(f"'{obj.name}' has no bounds (empty mesh?)")
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return (
        tuple(min(c[i] for c in corners) for i in range(3)),
        tuple(max(c[i] for c in corners) for i in range(3)),
    )


def _export_obj(obj: bpy.types.Object, path: str, unit_scale: float) -> list[int]:
    """Export the evaluated (modifier-applied) mesh, world transform baked
    in, converted to solver axes and to metres (``unit_scale`` metres per
    Blender unit, the same scale the domain bounds get). Returns the flat
    triangle list."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        positions, indices = _mesh_arrays(mesh, eval_obj.matrix_world, unit_scale)
    finally:
        eval_obj.to_mesh_clear()
    if not positions or not indices:
        raise MappingError(f"'{obj.name}' has no evaluated surface triangles")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_obj(path, positions, indices)
    return indices


def _mesh_arrays(mesh, matrix_world, unit_scale: float):
    """(positions, indices) in solver coordinates/metres, vectorized with NumPy."""
    coords = np.empty((len(mesh.vertices), 3), dtype=np.float64)
    mesh.vertices.foreach_get("co", coords.reshape(-1))
    hom = np.concatenate([coords, np.ones((len(coords), 1))], axis=1)
    world = hom @ np.array(matrix_world).T  # Blender (x, y, z, 1)
    positions = np.empty_like(world[:, :3])
    positions[:, 0] = world[:, 0]
    positions[:, 1] = world[:, 2]
    positions[:, 2] = -world[:, 1]
    positions *= unit_scale
    # Blender's own triangulation: correct for concave n-gons (a fan is not).
    mesh.calc_loop_triangles()
    tris = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    if matrix_world.to_3x3().determinant() < 0:
        tris = tris.reshape(-1, 3)[:, [0, 2, 1]].ravel()
    return positions.tolist(), tris.tolist()


# Largest vertex error allowed when dropping deformation keys that linear
# interpolation reproduces, relative to the collider's size.
DEFORM_KEY_TOLERANCE = 1e-5


def reduce_keys(shapes: list, tolerance: float) -> list[int]:
    """Indices of the per-frame ``shapes`` ((n, 3) arrays) to keep so that
    linear interpolation between them stays within ``tolerance`` of every
    frame. Holds and straight-line motion collapse to their end points."""
    keep = [0]
    last = len(shapes) - 1
    while keep[-1] < last:
        start, end = keep[-1], keep[-1] + 1
        while end < last:
            trial = end + 1
            step = shapes[trial] - shapes[start]
            if any(np.abs(shapes[start] + step * ((k - start) / (trial - start)) - shapes[k]).max() > tolerance
                   for k in range(start + 1, trial)):
                break
            end = trial
        keep.append(end)
    return keep


def _deform_keys(obj, matrices, local_shapes, times, tris, unit_scale):
    """(keys, indices) for ``ColliderSpec``: the collider's world-space shape
    per kept frame in solver axes and metres, with the first frame's
    triangles (Blender may split a quad differently as it bends)."""
    signs = {np.linalg.det(m[:3, :3]) > 0 for m in matrices}
    if len(signs) > 1:
        raise MappingError(f"collider '{obj.name}' turns inside out (its scale changes sign)")
    used, indices = np.unique(tris, return_inverse=True)
    shapes = []
    for k, matrix in enumerate(matrices):
        local = local_shapes[k if len(local_shapes) > 1 else 0].reshape(-1, 3)[used]
        world = (local @ matrix[:3, :3].T + matrix[:3, 3]) * unit_scale
        shapes.append(np.stack([world[:, 0], world[:, 2], -world[:, 1]], axis=1))
    size = float(max(np.ptp(shapes[0], axis=0).max(), 1e-12))
    digits = max(0, 6 - math.floor(math.log10(size)))
    keys = [(times[k], (np.round(shapes[k], digits) + 0.0).tolist())
            for k in reduce_keys(shapes, DEFORM_KEY_TOLERANCE * size)]
    return keys, indices.ravel().tolist()


def _local_coords(obj) -> np.ndarray:
    """Evaluated vertex coordinates in object space at the current frame."""
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    coords = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", coords)
    return coords


def _sample_poses(objects, frames: range) -> tuple[dict, dict, dict]:
    """Per object name: (location, quaternion wxyz, bounds, scale) per frame;
    world matrix per frame; and, for colliders whose mesh changes shape,
    local vertex coordinates per frame."""
    matrices = {obj.name: [] for obj in objects}
    shapes: dict[str, list] = {}
    samples = {obj.name: [] for obj in objects}
    # Evaluated geometry can animate independently of the object transform.
    # Check meshes with deformation-capable data/modifiers while sampling.
    check_geometry = {obj.name for obj in objects
                      if obj.modifiers or obj.data.shape_keys or obj.data.animation_data}
    reference_geometry = {}
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in objects:
            evaluated = obj.evaluated_get(depsgraph)
            loc, quat, scale = evaluated.matrix_world.decompose()
            matrices[obj.name].append(np.array(evaluated.matrix_world, np.float64))
            samples[obj.name].append((tuple(loc), tuple(quat), _world_bounds(evaluated), tuple(scale)))
            if obj.name in check_geometry:
                mesh = evaluated.data
                coords = np.empty(3 * len(mesh.vertices), np.float32)
                loops = np.empty(len(mesh.loops), np.int32)
                starts = np.empty(len(mesh.polygons), np.int32)
                mesh.vertices.foreach_get("co", coords)
                mesh.loops.foreach_get("vertex_index", loops)
                mesh.polygons.foreach_get("loop_start", starts)
                geometry = (coords, loops, starts)
                reference = reference_geometry.setdefault(obj.name, geometry)
                if obj.liquidizer.role == "COLLIDER":
                    if any(not np.array_equal(a, b) for a, b in zip(geometry[1:], reference[1:])) \
                            or len(coords) != len(reference[0]):
                        raise MappingError(
                            f"collider '{obj.name}' changes its topology at frame {frame}; a deforming "
                            "collider must keep the same vertices and faces (armatures, shape keys and "
                            "cloth do; remeshing and animated booleans do not)")
                    shapes.setdefault(obj.name, []).append(coords)
                elif any(not np.array_equal(a, b) for a, b in zip(geometry, reference)):
                    raise MappingError(f"'{obj.name}' has animated mesh geometry; only colliders can change shape")
    # Modifiers alone do not make a collider deform.
    shapes = {name: per_frame for name, per_frame in shapes.items()
              if any(not np.array_equal(per_frame[0], c) for c in per_frame[1:])}
    return samples, matrices, shapes


def _pose_changes(pose) -> tuple[bool, bool, bool]:
    """(moved, rotated, scaled) relative to the first sample."""
    loc0, quat0, _b0, scale0 = pose[0]
    moved = any(max(abs(loc[i] - loc0[i]) for i in range(3)) > 1e-6 for loc, *_ in pose[1:])
    # Vector part of q * conj(q0) (wxyz): exactly zero for an unchanged pose,
    # ~sin(angle/2) otherwise. Robust to float32 quats not being unit length.
    def turn(q):
        w0, x0, y0, z0 = quat0
        w, x, y, z = q
        vx = -w * x0 + x * w0 - y * z0 + z * y0
        vy = -w * y0 + y * w0 - z * x0 + x * z0
        vz = -w * z0 + z * w0 - x * y0 + y * x0
        return math.sqrt(vx * vx + vy * vy + vz * vz)
    rotated = any(turn(quat) > 1e-6 for _loc, quat, *_ in pose[1:])
    scaled = any(max(abs(sc[i] - scale0[i]) for i in range(3)) > 1e-6 * max(1.0, max(map(abs, scale0)))
                 for *_, sc in pose[1:])
    return moved, rotated, scaled


def _require_static(obj: bpy.types.Object, pose, role: str) -> None:
    moved, rotated, scaled = _pose_changes(pose)
    if moved or rotated or scaled:
        what = ", ".join(n for n, c in (("moves", moved), ("rotates", rotated), ("scales", scaled)) if c)
        raise MappingError(f"{role} '{obj.name}' is animated ({what}); {role}s must be static")


def _require_rigid(obj: bpy.types.Object, pose, role: str) -> None:
    if _pose_changes(pose)[2]:
        raise MappingError(f"{role} '{obj.name}' has animated scale; only location and "
                           "rotation can be animated (rigid motion)")


def fluid_velocity(obj: bpy.types.Object, props) -> tuple[float, float, float] | None:
    """Initial fluid velocity in solver axes (m/s), or None for at rest."""
    if props.fluid_velocity_mode == "MANUAL":
        vel = tuple(props.fluid_velocity)
        return blender_to_solver(vel) if any(vel) else None
    if props.fluid_velocity_mode == "AXIS":
        axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[props.fluid_axis]
        if not props.fluid_speed:
            return None
        # Object's local axis in world space; rotation only, object scale ignored.
        world = obj.matrix_world.to_quaternion() @ Vector(axis)
        return blender_to_solver(tuple(world.normalized() * props.fluid_speed))
    if props.fluid_target is not None and props.fluid_speed:
        delta = tuple(props.fluid_target.matrix_world.translation
                      - obj.matrix_world.translation)
        length = sum(v * v for v in delta) ** 0.5
        if length > 0:
            return blender_to_solver(tuple(v / length * props.fluid_speed for v in delta))
    return None


def domain_object(scene: bpy.types.Scene):
    """The (first) object with the Domain role, or None."""
    return next((o for o in scene.objects
                 if getattr(o, "liquidizer", None) is not None and o.liquidizer.role == "DOMAIN"
                 and o.type == "MESH"), None)


def closed_faces(obj) -> frozenset:
    """Solver faces a Domain object marks as walls."""
    return frozenset(BLENDER_TO_SOLVER_FACE[side] for side in BLENDER_TO_SOLVER_FACE
                     if getattr(obj.liquidizer, f"domain_closed_{side}"))


def tagged_domain_bounds(scene: bpy.types.Scene):
    """(lower, upper) union bounds of tagged objects (not the Domain) at the
    current frame, in Blender units. Display only; generation re-samples
    all frames."""
    tagged = [o for o in scene.objects
              if getattr(o, "liquidizer", None) is not None
              and o.liquidizer.role not in ("NONE", "DOMAIN")
              and o.type == "MESH"]
    if not tagged:
        return None
    bounds = [_world_bounds(o) for o in tagged]
    return (tuple(min(b[0][i] for b in bounds) for i in range(3)),
            tuple(max(b[1][i] for b in bounds) for i in range(3)))


def collect_specs(cache_dir: str):
    """Collect tagged objects. Returns (fluids, colliders, fluid_mesh_paths,
    inlets, outlets, domain); ``domain`` is None or ((lower, upper) in
    Blender units, closed solver faces) from the Domain object.

    Meshes are exported at the first timeline frame in metres; animated
    colliders and inlets get one solver motion key per frame, relative to
    that pose and pivoting about the object origin there
    (``rotation_center``). Fluids and outlets must be static. The scene's
    current frame is restored before returning.
    """
    scene = bpy.context.scene
    tagged = []
    for obj in scene.objects:
        props = getattr(obj, "liquidizer", None)
        if props is not None and props.role != "NONE":
            if obj.type != "MESH":
                raise MappingError(f"'{obj.name}' is tagged {props.role} but is not a MESH object")
            tagged.append(obj)
            # Objects tagged before role display existed (older files).
            apply_role_display(obj)
    unit_scale = scene.unit_settings.scale_length
    original_frame = scene.frame_current
    original_subframe = scene.frame_subframe
    try:
        frames = range(scene.frame_start, scene.frame_end + 1)
        samples, matrices, shapes = _sample_poses(tagged, frames)
        # Export at the reference (first) pose.
        scene.frame_set(scene.frame_start)
        fluids: list[FluidSpec] = []
        colliders: list[ColliderSpec] = []
        inlets: list[InletSpec] = []
        outlets: list[OutletSpec] = []
        fluid_mesh_paths: dict[str, str] = {}
        domain, domain_name = None, ""
        for obj in tagged:
            props = obj.liquidizer
            pose = samples[obj.name]
            lower = tuple(min(s[2][0][i] for s in pose) for i in range(3))
            upper = tuple(max(s[2][1][i] for s in pose) for i in range(3))
            if props.role == "DOMAIN":
                if domain is not None:
                    raise MappingError(f"more than one Domain object ('{domain_name}', '{obj.name}')")
                _require_static(obj, pose, "domain")
                domain, domain_name = ((lower, upper), closed_faces(obj)), obj.name
                continue
            rel = f"meshes/{quote(obj.name, safe='')}.obj"
            # Plane outlets are authored geometry (center/normal/extents),
            # not exported meshes.
            if not (props.role == "OUTLET" and props.outlet_geometry == "PLANE"):
                tris = _export_obj(obj, os.path.join(cache_dir, rel), unit_scale)
            if props.role == "FLUID":
                _require_static(obj, pose, "fluid")
                fluids.append(FluidSpec(
                    name=obj.name, lower=lower, upper=upper,
                    density=props.density, viscosity=props.viscosity,
                    surface_tension=props.surface_tension,
                    velocity=fluid_velocity(obj, props),
                ))
                fluid_mesh_paths[obj.name] = rel
            elif props.role == "COLLIDER":
                ref_loc = pose[0][0]
                times = [frame_time(scene.frame_start + idx, scene.frame_start,
                                    scene.render.fps, scene.render.fps_base)
                         for idx in range(len(pose))]
                if obj.name in shapes or _pose_changes(pose)[2]:
                    # Changing shape or scale: send the vertices themselves,
                    # with any rigid motion included.
                    local = shapes.get(obj.name)
                    if local is None:
                        local = [_local_coords(obj)]
                    deform_keys, deform_indices = _deform_keys(
                        obj, matrices[obj.name], local, times, np.asarray(tris), unit_scale)
                    colliders.append(ColliderSpec(
                        name=obj.name, lower=lower, upper=upper, invert=props.invert,
                        deform_keys=deform_keys, deform_indices=deform_indices))
                    continue
                # One key per frame, so holds and returns to the start pose
                # survive linear interpolation. Translation is the origin's
                # offset from the exported pose; rotation is the change since
                # the exported pose (the solver applies keys relative to it).
                offsets = [blender_to_solver(tuple(loc[i] - ref_loc[i] for i in range(3)))
                           for loc, _quat, _bounds, _scale in pose]
                translation_keys = list(zip(times, offsets))
                if all(max(abs(v) for v in off) <= 1e-9 for off in offsets):
                    translation_keys = []
                rotation_keys = relative_rotation_keys(
                    list(zip(times, (blender_quat_to_solver(quat) for _loc, quat, _b, _s in pose))))
                rotation_center = blender_to_solver(ref_loc) if rotation_keys else None
                colliders.append(ColliderSpec(
                    name=obj.name, lower=lower, upper=upper,
                    invert=props.invert, mesh_path=rel,
                    translation_keys=translation_keys, rotation_keys=rotation_keys,
                    rotation_center=rotation_center,
                ))
            elif props.role == "INLET":
                _require_rigid(obj, pose, "inlet")
                ref_loc = pose[0][0]
                times = [frame_time(scene.frame_start + idx, scene.frame_start,
                                    scene.render.fps, scene.render.fps_base)
                         for idx in range(len(pose))]
                offsets = [blender_to_solver(tuple(loc[i] - ref_loc[i] for i in range(3)))
                           for loc, _quat, _bounds, _scale in pose]
                translation_keys = list(zip(times, offsets))
                if all(max(abs(v) for v in off) <= 1e-9 for off in offsets):
                    translation_keys = []
                rotation_keys = relative_rotation_keys(
                    list(zip(times, (blender_quat_to_solver(quat) for _loc, quat, _b, _s in pose))))
                direction = (props.direction_x, props.direction_y, props.direction_z)
                inlets.append(InletSpec(
                    name=obj.name, lower=lower, upper=upper, mesh_path=rel,
                    max_velocity=props.max_velocity,
                    density=props.density, viscosity=props.viscosity,
                    surface_tension=props.surface_tension,
                    direction=blender_to_solver(direction) if any(direction) else None,
                    flip_normals=props.flip_normals,
                    translation_keys=translation_keys, rotation_keys=rotation_keys,
                    rotation_center=blender_to_solver(ref_loc) if rotation_keys else None,
                ))
            elif props.role == "OUTLET":
                if props.outlet_geometry == "PLANE":
                    _require_static(obj, pose, "outlet")
                    transform = obj.matrix_world
                    x_axis = transform.to_3x3() @ Vector((1, 0, 0))
                    y_axis = transform.to_3x3() @ Vector((0, 1, 0))
                    if not x_axis.length or not y_axis.length or abs(x_axis.normalized().dot(y_axis.normalized())) > 1e-6:
                        raise MappingError(f"outlet '{obj.name}' plane axes must be nonzero and orthogonal")
                    normal_axis = x_axis.cross(y_axis).normalized()
                    if transform.to_3x3().determinant() < 0:
                        normal_axis.negate()
                    normal = blender_to_solver(tuple(normal_axis))
                    tangent = blender_to_solver(tuple(x_axis.normalized()))
                    xs = [c[0] for c in obj.bound_box]
                    ys = [c[1] for c in obj.bound_box]
                    zs = [c[2] for c in obj.bound_box]
                    if max(zs) - min(zs) > 1e-6:
                        raise MappingError(f"outlet '{obj.name}' must be planar in local XY")
                    center = transform @ Vector(((min(xs) + max(xs)) / 2,
                                                 (min(ys) + max(ys)) / 2,
                                                 (min(zs) + max(zs)) / 2))
                    half_extents = (
                        (max(xs) - min(xs)) / 2 * x_axis.length,
                        (max(ys) - min(ys)) / 2 * y_axis.length,
                    )
                    outlets.append(OutletSpec(
                        name=obj.name, lower=lower, upper=upper, geometry="plane",
                        mode=props.outlet_mode, center=blender_to_solver(tuple(center)), normal=normal,
                        tangent=tangent, half_extents=half_extents,
                    ))
                else:
                    _require_static(obj, pose, "outlet")
                    outlets.append(OutletSpec(
                        name=obj.name, lower=lower, upper=upper, mesh_path=rel,
                        mode=props.outlet_mode, volume_rate=props.volume_rate,
                        orifice_area=props.orifice_area,
                        orifice_discharge_coefficient=props.orifice_discharge_coefficient,
                        orifice_line_pressure=props.orifice_line_pressure,
                    ))
        return fluids, colliders, fluid_mesh_paths, inlets, outlets, domain
    finally:
        scene.frame_set(original_frame, subframe=original_subframe)
