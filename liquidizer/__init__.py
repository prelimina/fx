# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Liquidizer: GPU liquid simulation (FLIP) for Blender.

Tag objects as Fluid / Collider / Inlet / Outlet, bake the liquid's surface to
a per-frame cache (or step a live preview), and play the cache back. The scene
becomes a setup file for the Prelimina engine, which runs as a separate
program (``bridge``). See README.md.
"""

from . import live, menus, operators, panels, playback, properties


def register():
    properties.register()
    operators.register()
    panels.register()
    playback.register()
    live.register()
    menus.register()


def unregister():
    menus.unregister()
    live.unregister()
    playback.unregister()
    panels.unregister()
    operators.unregister()
    properties.unregister()
