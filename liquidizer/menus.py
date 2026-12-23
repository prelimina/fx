# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Add-menu entries and one-click quick setups: Add > Liquidizer > Fluid / Obstacle / Inflow / Outflow, plus
Dam Break and Tank Fill presets that build a complete scene."""

from __future__ import annotations

import bpy


def _make_cube(name: str, location, size: float, role: str, **extra) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.liquidizer.role = role
    for key, value in extra.items():
        setattr(obj.liquidizer, key, value)
    return obj


def _make_plane(name: str, location, size: float, role: str, **extra) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.liquidizer.role = role
    for key, value in extra.items():
        setattr(obj.liquidizer, key, value)
    return obj


class LIQUIDIZER_OT_add_fluid(bpy.types.Operator):
    bl_idname = "liquidizer.add_fluid"
    bl_label = "Fluid"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _make_cube("Fluid", (0.0, 0.0, 1.0), 2.0, "FLUID")
        return {"FINISHED"}


class LIQUIDIZER_OT_add_obstacle(bpy.types.Operator):
    bl_idname = "liquidizer.add_obstacle"
    bl_label = "Obstacle"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _make_cube("Obstacle", (2.0, 0.0, 1.0), 1.0, "COLLIDER")
        return {"FINISHED"}


class LIQUIDIZER_OT_add_inflow(bpy.types.Operator):
    bl_idname = "liquidizer.add_inflow"
    bl_label = "Inflow"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _make_plane("Inflow", (0.0, 0.0, 2.0), 1.0, "INLET")
        obj.rotation_euler = (3.141592653589793, 0.0, 0.0)  # normal facing down
        return {"FINISHED"}


class LIQUIDIZER_OT_add_outflow(bpy.types.Operator):
    bl_idname = "liquidizer.add_outflow"
    bl_label = "Outflow"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _make_plane("Outflow", (0.0, 0.0, 0.01), 1.0, "OUTLET")
        return {"FINISHED"}


def _make_box(name: str, lower, upper, role: str, **extra) -> bpy.types.Object:
    """A cube spanning [lower, upper] in Blender units (object scale)."""
    center = tuple((lo + hi) / 2 for lo, hi in zip(lower, upper))
    obj = _make_cube(name, center, 1.0, role, **extra)
    obj.scale = tuple(hi - lo for lo, hi in zip(lower, upper))
    return obj


def _make_tank(lower, upper) -> bpy.types.Object:
    """Inverted (container) collider. Shown as a wireframe and kept out of
    renders: as a solid box it would hide the liquid inside it."""
    tank = _make_box("tank", lower, upper, "COLLIDER", invert=True)
    tank.display_type = "WIRE"
    tank.hide_render = True
    return tank


class LIQUIDIZER_OT_add_domain(bpy.types.Operator):
    """Box that sets the simulated region, fitted around the tagged
    objects (25% larger on each side)"""
    bl_idname = "liquidizer.add_domain"
    bl_label = "Domain"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import scene_io
        if scene_io.domain_object(context.scene) is not None:
            self.report({"ERROR"}, "The scene already has a Domain object")
            return {"CANCELLED"}
        bounds = scene_io.tagged_domain_bounds(context.scene)
        if bounds is None:
            lower, upper = (-2.0, -2.0, 0.0), (2.0, 2.0, 4.0)
        else:
            pad = [0.25 * (hi - lo) for lo, hi in zip(*bounds)]
            lower = tuple(lo - p for lo, p in zip(bounds[0], pad))
            upper = tuple(hi + p for hi, p in zip(bounds[1], pad))
        _make_box("Domain", lower, upper, "DOMAIN")
        return {"FINISHED"}


class LIQUIDIZER_OT_quick_setup_dam_break(bpy.types.Operator):
    """Closed 4 x 2 x 2 m tank with a water column held against its left
    wall at t = 0, which collapses across the floor"""
    bl_idname = "liquidizer.quick_setup_dam_break"
    bl_label = "Quick Setup: Dam Break"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        scene.liquidizer.resolution_cells = 64
        _make_tank((-2.0, -1.0, 0.0), (2.0, 1.0, 2.0))
        # Flush with the tank walls: an inset thinner than a cell leaves
        # sliver pockets that FLIP initialization rejects.
        _make_box("water", (-2.0, -1.0, 0.0), (-0.8, 1.0, 1.4), "FLUID")
        bpy.context.view_layer.objects.active = scene.objects["water"]
        return {"FINISHED"}


class LIQUIDIZER_OT_quick_setup_tank_fill(bpy.types.Operator):
    """Empty closed 2 x 2 x 2 m tank filled by an inflow near its lid"""
    bl_idname = "liquidizer.quick_setup_tank_fill"
    bl_label = "Quick Setup: Tank Fill"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        scene.liquidizer.resolution_cells = 32
        _make_tank((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
        inflow = _make_plane("inflow", (0.0, 0.0, 1.8), 0.5, "INLET", max_velocity=1.5)
        inflow.rotation_euler = (3.141592653589793, 0.0, 0.0)  # normal facing down
        bpy.context.view_layer.objects.active = inflow
        return {"FINISHED"}


def menu_func(self, context):
    layout = self.layout
    layout.separator()
    layout.label(text="Liquidizer")
    layout.operator("liquidizer.add_fluid")
    layout.operator("liquidizer.add_obstacle")
    layout.operator("liquidizer.add_inflow")
    layout.operator("liquidizer.add_outflow")
    layout.operator("liquidizer.add_domain")
    layout.separator()
    layout.operator("liquidizer.quick_setup_dam_break")
    layout.operator("liquidizer.quick_setup_tank_fill")


CLASSES = (
    LIQUIDIZER_OT_add_fluid, LIQUIDIZER_OT_add_obstacle, LIQUIDIZER_OT_add_inflow,
    LIQUIDIZER_OT_add_outflow, LIQUIDIZER_OT_add_domain, LIQUIDIZER_OT_quick_setup_dam_break,
    LIQUIDIZER_OT_quick_setup_tank_fill,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_add.append(menu_func)


def unregister():
    bpy.types.VIEW3D_MT_add.remove(menu_func)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
