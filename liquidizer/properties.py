# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Addon properties: scene-level simulation settings and per-object roles."""

from __future__ import annotations

import sys

import bpy

from .bridge import DEFAULT_BACKEND

ROLE_ITEMS = [
    ("NONE", "None", "Not used by Liquidizer"),
    ("FLUID", "Fluid", "Initial liquid volume (single-phase FLIP)"),
    ("COLLIDER", "Collider", "Solid wall / container"),
    ("INLET", "Inlet", "Mesh patch that emits fluid (max_velocity)"),
    ("OUTLET", "Outlet", "Disposal surface (mesh or plane): particles are removed through it"),
    ("DOMAIN", "Domain", "Box that sets the simulated region (optional; default: the tagged "
                         "objects' bounds plus a small margin, all sides open)"),
]

# Domain sides in Blender axes: (property, label).
DOMAIN_SIDES = (
    ("x_min", "X-"), ("x_max", "X+"),
    ("y_min", "Y-"), ("y_max", "Y+"),
    ("z_min", "Floor (Z-)"), ("z_max", "Top (Z+)"),
)

BACKEND_ITEMS = [
    ("auto", "Auto", "Let the solver pick the backend"),
    ("vulkan", "Vulkan", "Vulkan GPU backend"),
    ("cuda", "CUDA", "CUDA GPU backend"),
]
if sys.platform == "darwin":
    # Not "auto": the solver would try Vulkan (MoltenVK, if installed) first.
    BACKEND_ITEMS = [("metal", "Metal", "Metal GPU backend")]


# Roles whose object is authoring geometry, not scene geometry: shown as a
# wireframe and kept out of renders (the LiquidizerCache mesh is the liquid).
# Colliders stay as they are: they are usually the visible container.
HELPER_ROLES = {"FLUID", "INLET", "OUTLET", "DOMAIN"}
_SAVED_DISPLAY = "liquidizer_saved_display"


def apply_role_display(obj) -> None:
    """Show helper-role objects as wireframes, hidden in renders; restore
    the user's display settings when the role changes back. Idempotent:
    the saved settings mark objects already switched, so a user who turns
    the object back to solid afterwards keeps that choice."""
    saved = obj.get(_SAVED_DISPLAY)
    if obj.liquidizer.role in HELPER_ROLES:
        if saved is None:
            obj[_SAVED_DISPLAY] = {"display_type": obj.display_type,
                                   "hide_render": obj.hide_render}
            obj.display_type = "WIRE"
            obj.hide_render = True
    elif saved is not None:
        obj.display_type = saved.get("display_type", "TEXTURED")
        obj.hide_render = bool(saved.get("hide_render", False))
        del obj[_SAVED_DISPLAY]


def _role_update(self, _context) -> None:
    obj = self.id_data
    if isinstance(obj, bpy.types.Object):
        apply_role_display(obj)


def _playback_update(_self, context) -> None:
    from . import playback
    playback.show_playback_source(context.scene)
    if context.scene.liquidizer.playback:
        playback.invalidate()
        playback.load_frame(context.scene, context.scene.frame_current)


def _preview_particles_update(_self, context) -> None:
    # Deferred import: live imports bridge/playback, which is fine here.
    from . import live
    live.refresh_particles(context.scene)


class LiquidizerPreferences(bpy.types.AddonPreferences):
    """Install-level settings (Edit > Preferences > Add-ons > Liquidizer)."""
    bl_idname = __package__

    backend: bpy.props.EnumProperty(name="Backend", items=BACKEND_ITEMS, default=DEFAULT_BACKEND)
    lib_path: bpy.props.StringProperty(
        name="Engine library",
        description="A different simulation engine library. Empty: use $LIQUIDIZER_ENGINE, "
                    "then the engine that came with the add-on",
        default="", subtype="FILE_PATH",
    )

    def draw(self, _context):
        self.layout.prop(self, "backend")
        self.layout.prop(self, "lib_path")


def _preferences():
    addon = bpy.context.preferences.addons.get(__package__)
    return addon.preferences if addon is not None else None


def backend() -> str:
    """GPU backend from the add-on preferences (the platform's default when the add-on was
    loaded without a preferences entry, e.g. from a test script)."""
    prefs = _preferences()
    return prefs.backend if prefs is not None else DEFAULT_BACKEND


def lib_path() -> str:
    """Explicit library path from the preferences, or "" (search)."""
    prefs = _preferences()
    return prefs.lib_path if prefs is not None else ""


class LiquidizerSceneSettings(bpy.types.PropertyGroup):
    resolution_cells: bpy.props.IntProperty(
        name="Resolution (cells)",
        description="Cells across the longest edge of the tagged objects' bounding box; "
                    "the cell size is derived from this",
        default=128, min=8, max=1024,
    )
    cache_dir: bpy.props.StringProperty(
        name="Cache",
        description="Where generated setup JSON, exported meshes and the baked cache go "
                    "(// = .blend folder; a temp folder while the file is unsaved)",
        default="//liquidizer_cache",
    )
    setup_path: bpy.props.StringProperty(name="Generated setup", default="")
    playback: bpy.props.BoolProperty(
        name="Play back cache",
        description="Load baked frames as the timeline changes. Off after Render from "
                    "Alembic, which plays the bake through Blender's own cache instead",
        default=True, update=_playback_update,
    )
    preview_active: bpy.props.BoolProperty(name="Preview active", default=False, options={"SKIP_SAVE"})
    preview_particles: bpy.props.BoolProperty(
        name="Show particles",
        description="Live preview only: overlay the FLIP particle point cloud",
        default=False, update=_preview_particles_update)
    spray: bpy.props.BoolProperty(
        name="Spray",
        description="Bake fine droplets where the liquid is thrown apart, in place of "
                    "smooth blobs. Takes effect with the next bake",
        default=False)
    baking: bpy.props.BoolProperty(name="Baking", default=False, options={"SKIP_SAVE"})
    cache_path: bpy.props.StringProperty(name="Cache index (meta.json)", default="")
    cache_frames: bpy.props.IntProperty(name="Cached frames", default=0)
    last_status: bpy.props.StringProperty(name="Last status", default="")


class LiquidizerObjectSettings(bpy.types.PropertyGroup):
    role: bpy.props.EnumProperty(name="Role", items=ROLE_ITEMS, default="NONE",
                                 update=_role_update)
    invert: bpy.props.BoolProperty(
        name="Invert (container)", description="Solid is outside the mesh, e.g. a tank wall",
        default=False,
    )
    # Liquid properties, on Fluid and Inlet objects. Single-phase FLIP has
    # one liquid, so all Fluid and Inlet objects must use the same values.
    density: bpy.props.FloatProperty(name="Density (kg/m^3)", default=1000.0, min=0.001)
    viscosity: bpy.props.FloatProperty(name="Viscosity (Pa*s)", description="Dynamic viscosity",
                                       default=0.001, min=0.0, precision=5, step=0.01)
    surface_tension: bpy.props.FloatProperty(name="Surface tension (N/m)", default=0.0, min=0.0,
                                             precision=4, step=0.1)
    fluid_velocity_mode: bpy.props.EnumProperty(
        name="Initial velocity",
        items=[
            ("MANUAL", "Manual", "Set the initial velocity vector directly"),
            ("AXIS", "Axis", "Initial velocity along a local object axis"),
            ("TARGET", "Target", "Initial velocity toward a target object"),
        ],
        default="MANUAL",
    )
    fluid_velocity: bpy.props.FloatVectorProperty(
        name="Velocity", description="Initial velocity in Blender axes (m/s)",
        default=(0.0, 0.0, 0.0), subtype="VELOCITY", unit="VELOCITY",
    )
    fluid_axis: bpy.props.EnumProperty(
        name="Axis",
        items=[("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")],
        default="X",
    )
    fluid_speed: bpy.props.FloatProperty(
        name="Speed", description="Speed along the axis or toward the target (m/s)",
        default=1.0, min=0.0, unit="VELOCITY",
    )
    fluid_target: bpy.props.PointerProperty(
        name="Target", description="Object the fluid is initially flowing toward",
        type=bpy.types.Object,
    )
    max_velocity: bpy.props.FloatProperty(name="Max velocity (m/s)", description="Inlet inflow speed", default=0.5, min=0.001)
    direction_x: bpy.props.FloatProperty(
        name="Flow X",
        description="Flow direction in Blender world axes at the first frame; "
                    "it turns with the inlet. All zero = use mesh normal",
        default=0.0)
    direction_y: bpy.props.FloatProperty(name="Flow Y", default=0.0)
    direction_z: bpy.props.FloatProperty(name="Flow Z", default=0.0)
    flip_normals: bpy.props.BoolProperty(
        name="Flip normals", description="Reverse the inlet's emitter side", default=False,
    )
    domain_closed_x_min: bpy.props.BoolProperty(
        name="X- closed", description="Wall on this side; open sides remove liquid that reaches them")
    domain_closed_x_max: bpy.props.BoolProperty(
        name="X+ closed", description="Wall on this side; open sides remove liquid that reaches them")
    domain_closed_y_min: bpy.props.BoolProperty(
        name="Y- closed", description="Wall on this side; open sides remove liquid that reaches them")
    domain_closed_y_max: bpy.props.BoolProperty(
        name="Y+ closed", description="Wall on this side; open sides remove liquid that reaches them")
    domain_closed_z_min: bpy.props.BoolProperty(
        name="Floor closed", description="Wall on this side; open sides remove liquid that reaches them")
    domain_closed_z_max: bpy.props.BoolProperty(
        name="Top closed", description="Wall on this side; open sides remove liquid that reaches them")
    outlet_geometry: bpy.props.EnumProperty(
        name="Outlet geometry",
        items=[
            ("MESH", "Mesh", "Disposal surface from the mesh (static)"),
            ("PLANE", "Plane", "Finite rectangle from the local XY extents"),
        ],
        default="MESH",
    )
    outlet_mode: bpy.props.EnumProperty(
        name="Outlet mode",
        items=[
            ("disposal", "Disposal", "Particles are removed through the patch"),
            ("prescribed_outflow", "Prescribed outflow", "Fixed volume rate drain"),
            ("orifice", "Orifice", "Torricelli outflow against a line pressure"),
        ],
        default="disposal",
    )
    volume_rate: bpy.props.FloatProperty(
        name="Volume rate (m^3/s)", description="Prescribed outflow rate", default=0.001, min=1e-9,
    )
    orifice_area: bpy.props.FloatProperty(
        name="Orifice area (m^2)", description="Throat area the mesh port drains through",
        default=1e-4, min=1e-9,
    )
    orifice_discharge_coefficient: bpy.props.FloatProperty(
        name="Discharge coefficient",
        description="Torricelli coefficient C_d in (0, 1]", default=0.61, min=0.001, max=1.0,
    )
    orifice_line_pressure: bpy.props.FloatProperty(
        name="Line pressure (Pa)", description="Pressure behind the orifice, gauge to the ullage",
        default=0.0,
    )


CLASSES = (LiquidizerPreferences, LiquidizerSceneSettings, LiquidizerObjectSettings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.liquidizer = bpy.props.PointerProperty(type=LiquidizerSceneSettings)
    bpy.types.Object.liquidizer = bpy.props.PointerProperty(type=LiquidizerObjectSettings)


def unregister():
    del bpy.types.Object.liquidizer
    del bpy.types.Scene.liquidizer
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
