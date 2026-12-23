# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cache playback: load baked frames into a single mesh object.

One object (``LiquidizerCache``) is reused for every frame; its geometry
is rebuilt from the cache file on frame changes when playback is enabled.
Requires ``bpy``.
"""

from __future__ import annotations

import os
import tempfile

import bpy
import numpy as np

from . import cache_io, spray

CACHE_OBJECT_NAME = "LiquidizerCache"
ALEMBIC_OBJECT_NAME = "LiquidizerAlembic"
PARTICLES_OBJECT_NAME = "LiquidizerParticles"
SPRAY_OBJECT_NAME = "LiquidizerSpray"
SPRAY_ALEMBIC_OBJECT_NAME = "LiquidizerSprayAlembic"
_loaded_frame: tuple[int, str, int] | None = None
_suspended = False


def suspend() -> None:
    global _suspended
    _suspended = True


def resume() -> None:
    global _suspended
    _suspended = False


def invalidate() -> None:
    """Forget the loaded frame so the next load rebuilds it (after a bake)."""
    global _loaded_frame
    _loaded_frame = None


def resolve_cache_dir(raw: str) -> str:
    """Absolute cache directory for the ``cache_dir`` setting. ``//`` is
    the .blend's folder; an unsaved file has none (Blender would resolve
    it against its working directory, wherever it was launched), so it
    gets a per-user temp folder instead."""
    if raw.startswith("//"):
        if not bpy.data.filepath:
            return os.path.join(tempfile.gettempdir(), "liquidizer", raw[2:].strip("/\\") or "cache")
        return os.path.normpath(bpy.path.abspath(raw))
    return os.path.abspath(os.path.expanduser(raw))


def meta_path_for(scene: bpy.types.Scene) -> str:
    if scene.liquidizer.cache_path:
        return bpy.path.abspath(scene.liquidizer.cache_path)
    return os.path.join(resolve_cache_dir(scene.liquidizer.cache_dir), "cache", cache_io.META_NAME)


def solver_to_blender_array(positions, unit_scale: float) -> np.ndarray:
    """(n, 3) solver metres -> Blender axes (x, -z, y) in Blender units."""
    pos = np.asarray(positions, np.float32).reshape(-1, 3)
    to_bu = np.float32(1.0 / unit_scale)
    out = np.empty_like(pos)
    out[:, 0] = pos[:, 0] * to_bu
    out[:, 1] = pos[:, 2] * -to_bu
    out[:, 2] = pos[:, 1] * to_bu
    return out


def output_object(scene: bpy.types.Scene, name: str):
    """Find an addon-owned output even if Blender renamed it on creation."""
    obj = scene.objects.get(name)
    if obj is not None and obj.type == "MESH" and obj.get("liquidizer_output") == name:
        return obj
    return next((obj for obj in scene.objects
                 if obj.type == "MESH" and obj.get("liquidizer_output") == name), None)


VELOCITY_ATTRIBUTE = "velocity"


def _fill_with_velocity(scene, mesh, positions, indices, velocities) -> int:
    """Solver-space triangles and velocities into ``mesh``; triangle count."""
    scale = scene.unit_settings.scale_length
    verts = solver_to_blender_array(positions, scale)
    loops = np.asarray(indices, np.int32).ravel()
    if len(loops) % 3:
        raise ValueError("indices must be a multiple of 3")
    fill_triangles(mesh, verts, loops)
    vel = np.asarray(velocities, np.float32).reshape(-1, 3)
    if len(vel) and len(vel) == len(verts):
        attr = mesh.attributes.get(VELOCITY_ATTRIBUTE) or mesh.attributes.new(
            VELOCITY_ATTRIBUTE, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", solver_to_blender_array(vel, scale).ravel())
    return len(loops) // 3


def update_cache_object(scene: bpy.types.Scene, positions, indices, velocities=()) -> None:
    """Rebuild the LiquidizerCache object from solver-coordinate geometry:
    (n, 3) positions in metres and a flat triangle list. Vectorized
    (foreach_set), no per-vertex Python. ``velocities`` ((n, 3) m/s, may be
    empty) become the ``velocity`` point attribute in Blender units per
    second, which Cycles uses for motion blur on a mesh whose topology
    changes every frame (and which Alembic export carries along)."""
    global _loaded_frame
    obj = output_object(scene, CACHE_OBJECT_NAME)
    if obj is None:
        obj = bpy.data.objects.new(CACHE_OBJECT_NAME, bpy.data.meshes.new(CACHE_OBJECT_NAME))
        obj["liquidizer_output"] = CACHE_OBJECT_NAME
        scene.collection.objects.link(obj)
        obj.data.materials.append(water_material())
        # The frame-change handler rebuilds this mesh; rendering an
        # animation while the UI can still touch scene data races with it
        # (Blender's documented requirement for handler-driven geometry).
        scene.render.use_lock_interface = True
    mesh_data = obj.data
    tris = _fill_with_velocity(scene, mesh_data, positions, indices, velocities)
    if tris:
        mesh_data.shade_smooth()
    obj.matrix_world.identity()
    _loaded_frame = None


WATER_MATERIAL_NAME = "LiquidizerWater"


def water_material() -> bpy.types.Material:
    """Default material for the cache mesh: clear water (Principled BSDF,
    full transmission, IOR 1.333) that renders in Cycles and EEVEE, with a
    blue viewport colour so the liquid stands out in Solid shading. Reused
    if it already exists, so user edits to it are kept."""
    mat = bpy.data.materials.get(WATER_MATERIAL_NAME)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(WATER_MATERIAL_NAME)
    mat.diffuse_color = (0.30, 0.55, 0.90, 1.0)  # Solid-mode viewport colour
    if not getattr(mat, "node_tree", None) and hasattr(mat, "use_nodes"):
        mat.use_nodes = True  # Blender 4.x; 5.x materials always have nodes
    tree = getattr(mat, "node_tree", None)
    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if tree else None
    if bsdf is not None:
        for name, value in (("Base Color", (0.80, 0.92, 1.0, 1.0)), ("Roughness", 0.02),
                            ("IOR", 1.333), ("Transmission Weight", 1.0)):
            socket = bsdf.inputs.get(name)
            if socket is not None:
                socket.default_value = value
    return mat


SPRAY_MATERIAL_NAME = "LiquidizerSprayWater"


def spray_material() -> bpy.types.Material:
    """Default spray material. A cloud of droplets looks white because light
    scatters from one to the next, more often than a render follows it: a
    bright, partly transmitting surface stands in for that."""
    mat = bpy.data.materials.get(SPRAY_MATERIAL_NAME)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(SPRAY_MATERIAL_NAME)
    mat.diffuse_color = (0.92, 0.96, 1.0, 1.0)
    if not getattr(mat, "node_tree", None) and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    tree = getattr(mat, "node_tree", None)
    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if tree else None
    if bsdf is not None:
        for name, value in (("Base Color", (0.92, 0.96, 1.0, 1.0)), ("Roughness", 0.35),
                            ("IOR", 1.333), ("Transmission Weight", 0.35)):
            socket = bsdf.inputs.get(name)
            if socket is not None:
                socket.default_value = value
    return mat


def _spray_node_tree() -> bpy.types.GeometryNodeTree:
    """One point per face, of radius sqrt(area); see spray.droplet_triangles."""
    tree = bpy.data.node_groups.get(SPRAY_OBJECT_NAME)
    if tree is not None and tree.bl_idname == "GeometryNodeTree":
        return tree
    tree = bpy.data.node_groups.new(SPRAY_OBJECT_NAME, "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    group_in, group_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    area, root = nodes.new("GeometryNodeInputMeshFaceArea"), nodes.new("ShaderNodeMath")
    root.operation = "SQRT"
    points = nodes.new("GeometryNodeMeshToPoints")
    points.mode = "FACES"
    material = nodes.new("GeometryNodeSetMaterial")
    material.inputs["Material"].default_value = spray_material()
    links.new(area.outputs["Area"], root.inputs[0])
    links.new(group_in.outputs["Geometry"], points.inputs["Mesh"])
    links.new(root.outputs[0], points.inputs["Radius"])
    links.new(points.outputs["Points"], material.inputs["Geometry"])
    links.new(material.outputs["Geometry"], group_out.inputs["Geometry"])
    return tree


def add_spray_modifier(obj: bpy.types.Object) -> None:
    obj.modifiers.new(name="Spray", type="NODES").node_group = _spray_node_tree()


def update_spray_object(scene: bpy.types.Scene, records, spacing: float) -> None:
    """Rebuild LiquidizerSpray from one frame's records. Created on the first
    frame that has any."""
    obj = output_object(scene, SPRAY_OBJECT_NAME)
    if obj is None:
        if not len(records):
            return
        obj = bpy.data.objects.new(SPRAY_OBJECT_NAME, bpy.data.meshes.new(SPRAY_OBJECT_NAME))
        obj["liquidizer_output"] = SPRAY_OBJECT_NAME
        scene.collection.objects.link(obj)
        add_spray_modifier(obj)
        show_playback_source(scene)
    _fill_with_velocity(scene, obj.data, *spray.droplet_triangles(*spray.droplets(records, spacing)))
    obj.matrix_world.identity()


def fill_triangles(mesh: bpy.types.Mesh, verts, loops) -> None:
    """Replace ``mesh``'s geometry with triangles: ``verts`` (n, 3) or flat
    float32 Blender-space positions, ``loops`` a flat vertex-index list.

    Writes the ``position`` and ``.corner_vert`` attributes directly:
    ``loops.foreach_set("vertex_index")`` goes through per-loop RNA and
    alone took 84 ms of a 114 ms rebuild of a 196k-vertex surface (1M-
    particle dam break); this path takes ~19 ms in total."""
    verts = np.ascontiguousarray(verts, np.float32).ravel()
    loops = np.ascontiguousarray(loops, np.int32).ravel()
    tris = len(loops) // 3
    mesh.clear_geometry()
    mesh.vertices.add(len(verts) // 3)
    mesh.loops.add(len(loops))
    mesh.polygons.add(tris)
    position = mesh.attributes.get("position")
    corner_vert = mesh.attributes.get(".corner_vert")
    if position is not None and corner_vert is not None:
        position.data.foreach_set("vector", verts)
        corner_vert.data.foreach_set("value", loops)
    else:  # older layouts without the generic attributes
        mesh.vertices.foreach_set("co", verts)
        mesh.loops.foreach_set("vertex_index", loops)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * tris, 3, dtype=np.int32))
    mesh.update()


def _particles_node_tree() -> bpy.types.GeometryNodeTree:
    """Geometry-nodes tree converting the mesh's vertices to a point
    cloud (the viewport has no POINTS display type for mesh objects)."""
    tree = bpy.data.node_groups.get(PARTICLES_OBJECT_NAME)
    if tree is not None and tree.bl_idname == "GeometryNodeTree":
        if "Radius" in tree.interface.items_tree:
            return tree
        bpy.data.node_groups.remove(tree)  # pre-radius version of this tree
    tree = bpy.data.node_groups.new(PARTICLES_OBJECT_NAME, "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT",
                              socket_type="NodeSocketGeometry")
    radius = tree.interface.new_socket(name="Radius", in_out="INPUT",
                                       socket_type="NodeSocketFloat")
    radius.default_value = 0.02
    radius.min_value = 0.0
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT",
                              socket_type="NodeSocketGeometry")
    group_in = tree.nodes.new("NodeGroupInput")
    group_out = tree.nodes.new("NodeGroupOutput")
    mesh_to_points = tree.nodes.new("GeometryNodeMeshToPoints")
    tree.links.new(group_in.outputs["Geometry"], mesh_to_points.inputs["Mesh"])
    tree.links.new(group_in.outputs["Radius"], mesh_to_points.inputs["Radius"])
    tree.links.new(mesh_to_points.outputs["Points"], group_out.inputs["Geometry"])
    return tree


def _modifier_input_slot(modifier, identifier):
    """(container, key) holding a Geometry-nodes modifier input value:
    Blender 5.x keeps them in ``modifier.properties.inputs[id]["value"]``,
    4.x as ID properties ``modifier[id]``."""
    properties = getattr(modifier, "properties", None)
    if properties is not None and hasattr(properties, "inputs"):
        return properties.inputs[identifier], "value"
    return modifier, identifier


def set_modifier_input(modifier, name: str, value) -> None:
    identifier = modifier.node_group.interface.items_tree[name].identifier
    container, key = _modifier_input_slot(modifier, identifier)
    container[key] = value


def get_modifier_input(modifier, name: str):
    identifier = modifier.node_group.interface.items_tree[name].identifier
    container, key = _modifier_input_slot(modifier, identifier)
    return container[key]


def particle_radius_bu(spacing_m: float, unit_scale: float) -> float:
    """Display radius in Blender units: a quarter cell, i.e. touching points
    at FLIP's usual two particles per cell per axis."""
    return 0.25 * spacing_m / unit_scale


def update_particles_object(scene: bpy.types.Scene, positions, spacing_m: float) -> None:
    """Rebuild the LiquidizerParticles point cloud from solver-coordinate
    positions (metres): a vertices-only mesh converted to points by a
    Geometry-nodes modifier, drawn at a radius derived from the cell
    spacing (metres). Used by live preview only (particles are not part
    of the baked cache)."""
    obj = output_object(scene, PARTICLES_OBJECT_NAME)
    if obj is None:
        obj = bpy.data.objects.new(PARTICLES_OBJECT_NAME,
                                   bpy.data.meshes.new(PARTICLES_OBJECT_NAME))
        obj["liquidizer_output"] = PARTICLES_OBJECT_NAME
        scene.collection.objects.link(obj)
        modifier = obj.modifiers.new(name="Particles", type="NODES")
        modifier.node_group = _particles_node_tree()
    modifier = obj.modifiers.get("Particles")
    if modifier is not None:
        if modifier.node_group is None or "Radius" not in modifier.node_group.interface.items_tree:
            modifier.node_group = _particles_node_tree()
        set_modifier_input(modifier, "Radius",
                           particle_radius_bu(spacing_m, scene.unit_settings.scale_length))
    verts = solver_to_blender_array(positions, scene.unit_settings.scale_length)
    mesh_data = obj.data
    mesh_data.clear_geometry()
    mesh_data.vertices.add(len(verts))
    mesh_data.vertices.foreach_set("co", verts.ravel())
    mesh_data.update()
    obj.matrix_world.identity()


def mesh_snapshot(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    """(vertex coords, triangle loop vertex indices) of a triangle mesh."""
    mesh = obj.data
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", co)
    loops = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    return co, loops


def restore_mesh_snapshot(obj: bpy.types.Object, snapshot: tuple[np.ndarray, np.ndarray]) -> None:
    """Put back geometry saved by ``mesh_snapshot`` (Blender space)."""
    co, loops = snapshot
    tris = len(loops) // 3
    mesh = obj.data
    fill_triangles(mesh, co, loops)
    if tris:
        mesh.shade_smooth()


def remove_alembic_object(scene: bpy.types.Scene) -> None:
    """Remove the Render-from-Alembic objects and their unused cache file."""
    for name in (ALEMBIC_OBJECT_NAME, SPRAY_ALEMBIC_OBJECT_NAME):
        _remove_alembic_object(scene, name)


def _remove_alembic_object(scene: bpy.types.Scene, name: str) -> None:
    obj = output_object(scene, name)
    if obj is None:
        return
    mesh = obj.data
    cache_files = {m.cache_file for m in obj.modifiers if m.type == "MESH_SEQUENCE_CACHE" and m.cache_file}
    bpy.data.objects.remove(obj, do_unlink=True)
    if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
        bpy.data.meshes.remove(mesh)
    for cache in cache_files:
        if cache.users == 0:
            bpy.data.batch_remove([cache])  # cache_files has no remove()


def show_playback_source(scene: bpy.types.Scene) -> None:
    """Show either the handler-driven LiquidizerCache (playback on) or the
    LiquidizerAlembic object (playback off), never both, in viewport and
    render."""
    use_handler = scene.liquidizer.playback
    alembic = output_object(scene, ALEMBIC_OBJECT_NAME)
    cache = output_object(scene, CACHE_OBJECT_NAME)
    if alembic is None:
        use_handler = True
    for obj in (cache, output_object(scene, SPRAY_OBJECT_NAME)):
        if obj is not None:
            obj.hide_viewport = obj.hide_render = not use_handler
    for obj in (alembic, output_object(scene, SPRAY_ALEMBIC_OBJECT_NAME)):
        if obj is not None:
            obj.hide_viewport = obj.hide_render = use_handler


def remove_particles_object(scene: bpy.types.Scene) -> None:
    obj = output_object(scene, PARTICLES_OBJECT_NAME)
    if obj is not None:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def clear_spray(scene: bpy.types.Scene) -> None:
    obj = output_object(scene, SPRAY_OBJECT_NAME)
    if obj is not None:
        obj.data.clear_geometry()
        obj.data.update()


def clear_surface(scene: bpy.types.Scene) -> None:
    obj = output_object(scene, CACHE_OBJECT_NAME)
    if obj is not None:
        obj.data.clear_geometry()
        obj.data.update()
    clear_spray(scene)
    invalidate()


def load_frame(scene: bpy.types.Scene, frame: int) -> bool:
    """Load `frame` into the LiquidizerCache object. Returns False when no
    cache (or no such frame) exists; never raises for missing files."""
    global _loaded_frame
    path = meta_path_for(scene)
    try:
        meta = cache_io.read_meta(path)
        entry = next((f for f in meta.get("frames", []) if f["frame"] == frame), None)
        if entry is None:
            raise ValueError("Frame is not indexed")
        mesh = cache_io.read_frame(os.path.join(os.path.dirname(path), entry["file"]))
        if mesh.frame != frame:
            raise ValueError("Cache frame does not match index")
        droplets = (cache_io.read_spray(os.path.join(os.path.dirname(path), entry["spray"]))
                    if entry.get("spray") else None)
    except (OSError, ValueError, KeyError, TypeError):
        clear_surface(scene)
        return False
    update_cache_object(scene, mesh.positions, mesh.indices, mesh.velocities)
    if droplets is None:
        clear_spray(scene)
    else:
        update_spray_object(scene, droplets, float(meta["spacing"]))
    _loaded_frame = (scene.as_pointer(), path, frame)
    return True


@bpy.app.handlers.persistent
def _on_frame_change(scene: bpy.types.Scene, _depsgraph) -> None:
    if _suspended or not scene.liquidizer.playback or scene.liquidizer.preview_active or scene.liquidizer.baking:
        return
    if _loaded_frame == (scene.as_pointer(), meta_path_for(scene), scene.frame_current):
        if output_object(scene, CACHE_OBJECT_NAME) is not None:
            return
    load_frame(scene, scene.frame_current)


def register():
    bpy.app.handlers.frame_change_pre.append(_on_frame_change)


def unregister():
    if _on_frame_change in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(_on_frame_change)
