# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""N-panel panels: a helper (simulation settings, grid info, bake/cache)
and a per-object role panel, and the progress of the engine's first start.
Draw only — generation lives in ``operators``/``scene_io``."""

from __future__ import annotations

import os

import bpy
import bpy.utils.previews

from . import bridge, mapping, operators, properties, scene_io


OPTIMIZING = "Optimizing Liquidizer for your PC"
_icons = None  # preview collection, while registered
_shown: str | None = None  # the optimizing text in the status bar


def _show_optimizing() -> float:
    """Timer: keep the status bar, which shows with the sidebar closed too, and
    the panel's progress bar up to date during the engine's first start."""
    global _shown
    start = bridge.first_start
    text = None if start is None else f"{OPTIMIZING}: {start.share:.0%}. Only the first time and after updates."
    if text != _shown:
        _shown = text
        for window in bpy.context.window_manager.windows:
            window.workspace.status_text_set(text)
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    return 0.25


class LIQUIDIZER_PT_simulation(bpy.types.Panel):
    bl_label = "Liquidizer"
    bl_idname = "LIQUIDIZER_PT_simulation"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Liquidizer"

    def draw_header(self, context):
        self.layout.label(icon_value=_icons["logo"].icon_id)

    def draw(self, context):
        layout = self.layout
        props = context.scene.liquidizer
        if bridge.particle_limit != 0:
            column = layout.column(align=True)  # short lines: the sidebar is narrow
            column.label(text="Alpha: up to 1 million particles")
            column.label(text='Credit: "Made with Liquidizer"')
            column.operator("wm.url_open", text="Limit and Credit", icon="URL").url = bridge.LIMIT_URL
        # Everything else is automatic: domain = tagged objects' bounds,
        # adaptive CFL step, gravity from Scene > Gravity; backend and
        # library live in the add-on preferences.
        layout.prop(props, "resolution_cells")
        layout.prop(props, "cache_dir")
        layout.separator()
        if props.baking:
            layout.operator("liquidizer.stop_bake")
        else:
            layout.operator("liquidizer.bake_cache")
            resume_after = operators.resumable_frame(context.scene)
            if resume_after is not None:
                op = layout.operator("liquidizer.bake_cache", text=f"Resume Bake (after frame {resume_after})")
                op.resume = True
        layout.operator("liquidizer.refresh_cache")
        layout.operator("liquidizer.export_alembic")
        layout.operator("liquidizer.render_from_alembic")
        layout.operator("liquidizer.clear_cache")
        layout.prop(props, "playback")
        if props.preview_active:
            layout.operator("liquidizer.stop_preview")
        else:
            layout.operator("liquidizer.start_preview")
        layout.prop(props, "preview_particles")
        if props.cache_path:
            layout.label(text=f"Cache: {props.cache_frames} frames")
        start = bridge.first_start  # once: the bake's thread clears it
        if start is not None:
            layout.label(text=OPTIMIZING, icon="INFO")
            layout.progress(factor=start.share, text=f"{start.share:.0%}")
            layout.label(text="Only the first time and after updates")
        elif props.last_status:
            layout.label(text=props.last_status, icon="INFO")
        box = layout.box()
        box.label(text="Grid Info (current frame)", icon="GRID")
        bounds = scene_io.tagged_domain_bounds(context.scene)
        domain_obj = scene_io.domain_object(context.scene)
        if domain_obj is not None:
            bounds = scene_io._world_bounds(domain_obj)
        if bounds is None:
            box.label(text="Tag at least one object as Fluid/Collider/Inlet/Outlet")
        else:
            lo, hi, spacing = mapping.domain_box(*bounds, mapping.Settings(
                resolution_cells=props.resolution_cells,
                unit_scale=context.scene.unit_settings.scale_length,
                domain=bounds if domain_obj is not None else None,
                closed_faces=(scene_io.closed_faces(domain_obj) if domain_obj is not None
                              else frozenset())))
            if domain_obj is not None:
                closed = [label for side, label in properties.DOMAIN_SIDES
                          if getattr(domain_obj.liquidizer, f"domain_closed_{side}")]
                box.label(text=f"Domain object: {domain_obj.name}; closed: "
                               + (", ".join(closed) if closed else "none (all open)"))
            else:
                box.label(text="Auto domain: tagged objects + 3 cells, all sides open")
            if spacing <= 0:
                box.label(text="Domain has zero extent")
                return
            voxels = [max(1, round((hi[i] - lo[i]) / spacing)) for i in range(3)]
            fmt = lambda v: "(" + ", ".join(f"{c:.3g}" for c in v) + ")"  # noqa: E731
            box.label(text=f"Domain: {fmt(lo)} .. {fmt(hi)} m")
            box.label(text=f"Voxel size: {spacing:.6g} m")
            box.label(text=f"Voxels: {voxels}  ({voxels[0] * voxels[1] * voxels[2]} total)")


def _draw_liquid(layout, props) -> None:
    box = layout.box()
    box.label(text="Liquid (same on all Fluids/Inlets)")
    box.prop(props, "density")
    box.prop(props, "viscosity")
    box.prop(props, "surface_tension")


class LIQUIDIZER_PT_object(bpy.types.Panel):
    bl_label = "Liquidizer Role"
    bl_idname = "LIQUIDIZER_PT_object"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Liquidizer"
    # No bl_context: in the 3D View sidebar it is matched against the mode
    # ("objectmode", ...), so "object" hid this panel everywhere.

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def draw(self, context):
        layout = self.layout
        props = context.active_object.liquidizer
        layout.prop(props, "role")
        if props.role == "COLLIDER":
            layout.prop(props, "invert")
        elif props.role == "FLUID":
            _draw_liquid(layout, props)
            layout.prop(props, "fluid_velocity_mode")
            if props.fluid_velocity_mode == "MANUAL":
                layout.prop(props, "fluid_velocity")
            elif props.fluid_velocity_mode == "AXIS":
                layout.prop(props, "fluid_axis")
                layout.prop(props, "fluid_speed")
            else:
                layout.prop(props, "fluid_target")
                layout.prop(props, "fluid_speed")
        elif props.role == "OUTLET":
            layout.prop(props, "outlet_geometry")
            if props.outlet_geometry == "PLANE":
                layout.label(text="Plane: disposal only; outlets must be static")
                if props.outlet_mode != "disposal":
                    layout.prop(props, "outlet_mode")
            else:
                layout.prop(props, "outlet_mode")
                if props.outlet_mode == "prescribed_outflow":
                    layout.prop(props, "volume_rate")
                elif props.outlet_mode == "orifice":
                    layout.prop(props, "orifice_area")
                    layout.prop(props, "orifice_discharge_coefficient")
                    layout.prop(props, "orifice_line_pressure")
        elif props.role == "DOMAIN":
            layout.label(text="Walls (other sides remove liquid):")
            sides = properties.DOMAIN_SIDES
            for low, high in zip(sides[0::2], sides[1::2]):  # one axis per row
                row = layout.row(align=True)
                for side, label in (low, high):
                    row.prop(props, f"domain_closed_{side}", text=label, toggle=True)
        elif props.role == "INLET":
            layout.prop(props, "max_velocity")
            layout.prop(props, "direction_x")
            layout.prop(props, "direction_y")
            layout.prop(props, "direction_z")
            layout.prop(props, "flip_normals")
            _draw_liquid(layout, props)


CLASSES = (LIQUIDIZER_PT_simulation, LIQUIDIZER_PT_object)


def register():
    global _icons
    _icons = bpy.utils.previews.new()
    _icons.load("logo", os.path.join(os.path.dirname(__file__), "logo.png"), "IMAGE")
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.timers.register(_show_optimizing, persistent=True)


def unregister():
    bpy.app.timers.unregister(_show_optimizing)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    bpy.utils.previews.remove(_icons)
