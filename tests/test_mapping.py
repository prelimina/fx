"""Pure-Python tests for liquidizer/mapping.py (no bpy needed).

Run from the repo root:  python3 -m pytest tests/test_mapping.py -q
"""

import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "liquidizer"))
import mapping  # noqa: E402
from mapping import (  # noqa: E402
    ColliderSpec, FluidSpec, MappingError, Settings, blender_to_solver,
    blender_to_solver_bounds, build_setup, write_obj,
)


def user_outlets(gen):
    """Outlets from scene objects, without the open domain faces."""
    return [o for o in gen.setup["scene"]["outlets"]
            if not o["name"].startswith(mapping.OPEN_FACE_PREFIX)]


class TestAxes(unittest.TestCase):
    def test_blender_to_solver(self):
        # Blender Z is up: (x, y, z) -> solver (x, z, -y)
        self.assertEqual(blender_to_solver((1.0, 2.0, 3.0)), (1.0, 3.0, -2.0))

    def test_solver_to_blender_is_inverse(self):
        self.assertEqual(mapping.solver_to_blender((1.0, 3.0, -2.0)), (1.0, 2.0, 3.0))

    def test_bounds_reordered(self):
        lo, hi = blender_to_solver_bounds((0.0, 0.0, 1.0), (2.0, 3.0, 4.0))
        self.assertEqual(lo, (0.0, 1.0, -3.0))
        self.assertEqual(hi, (2.0, 4.0, 0.0))


class TestBuildSetup(unittest.TestCase):
    def fluid(self, name="water", **kw):
        kw.setdefault("lower", (0.0, 0.0, 0.0))
        kw.setdefault("upper", (1.0, 1.0, 1.0))
        return FluidSpec(name=name, **kw)

    def test_domain_spacing_gravity(self):
        gen = build_setup([self.fluid()], [], Settings(resolution_cells=100, domain_margin=0.1,
                                                       margin_cells=0))
        self.assertEqual(gen.domain_lower, (-0.1, -0.1, -1.1))
        for got, want in zip(gen.domain_upper, (1.1, 1.1, 0.1)):
            self.assertAlmostEqual(got, want, places=12)
        self.assertTrue(math.isclose(gen.spacing, 1.2 / 100))
        self.assertEqual(gen.setup["domain"]["gravity"], {"type": "constant", "value": [0.0, -9.81, 0.0]})
        self.assertEqual(json.dumps(gen.setup["domain"]["gravity"]["value"]), "[0.0, -9.81, 0.0]")  # no -0.0
        self.assertEqual(gen.setup["time"]["dt_max"], 0.005)
        self.assertNotIn("dt_max", build_setup([self.fluid()], [], Settings(dt_max=None)).setup["time"])
        tilted = build_setup([self.fluid()], [], Settings(gravity=(1.0, 2.0, -9.0)))
        self.assertEqual(tilted.setup["domain"]["gravity"]["value"], [1.0, -9.0, -2.0])
        # Default: spacing from the objects' bounds, then 3 cells of headroom
        # (liquid starting against a domain face sticks to it).
        default = build_setup([self.fluid()], [], Settings(resolution_cells=10))
        self.assertTrue(math.isclose(default.spacing, 0.1))
        for got, want in zip(default.domain_lower + default.domain_upper,
                             (-0.3, -0.3, -1.3, 1.3, 1.3, 0.3)):
            self.assertTrue(math.isclose(got, want, abs_tol=1e-12), (got, want))
        self.assertEqual({o["condition"]["backflow"]["mode"] for o in default.setup["scene"]["outlets"]},
                         {"clamp"})
        self.assertEqual(gen.setup["solver"], "flip")
        self.assertEqual(gen.setup["flip"]["variant"], "single_phase")
        # Particle ceiling: full domain at 8 per cell + 25%, never below 1M.
        self.assertEqual(gen.setup["flip"]["particles"]["max_particles"], int(1.25 * 8 * 100 ** 3))
        coarse = build_setup([self.fluid()], [], Settings(resolution_cells=8))
        self.assertEqual(coarse.setup["flip"]["particles"]["max_particles"], 1_000_000)
        big = build_setup([self.fluid()], [], Settings(resolution_cells=200, margin_cells=0))
        self.assertEqual(big.setup["flip"]["particles"]["max_particles"], int(1.25 * 8 * 200 ** 3))
        self.assertEqual(gen.setup["surface_mesh"], {"cut_at_solid": False})  # closed liquid
        # Open by default: six atmospheric face outlets that remove liquid.
        self.assertNotIn("boundaries", gen.setup)
        faces = [o for o in gen.setup["scene"]["outlets"] if o["geometry"]["type"] == "domain_face"]
        self.assertEqual(sorted(o["geometry"]["face"] for o in faces), sorted(mapping.DOMAIN_FACES))
        self.assertTrue(all(o["condition"]["type"] == "pressure" and o["particles"]["mode"] == "remove"
                            for o in faces))
        closed = build_setup([self.fluid()], [], Settings(closed_faces=frozenset(mapping.DOMAIN_FACES)))
        self.assertEqual([b["type"] for b in closed.setup["boundaries"]], ["wall"] * 6)
        self.assertEqual(closed.setup["scene"]["outlets"], [])
        with self.assertRaisesRegex(MappingError, "reserved"):
            build_setup([self.fluid()], [], Settings(), outlets=[mapping.OutletSpec(
                name="liquidizer-open-x_min", lower=(0, 0, 0), upper=(1, 1, 1), mesh_path="m.obj")])

    def test_fluid_box_interface_in_solver_axes(self):
        gen = build_setup([self.fluid(lower=(0.0, 0.0, 1.0), upper=(2.0, 3.0, 4.0))], [], Settings())
        iface = gen.setup["scene"]["initial_interfaces"][0]
        self.assertEqual(iface["type"], "box")
        self.assertEqual(iface["lower"], [0.0, 1.0, -3.0])
        self.assertEqual(iface["upper"], [2.0, 4.0, 0.0])

    def test_fluid_mesh_interface_uses_path(self):
        gen = build_setup([self.fluid()], [], Settings(),
                          fluid_mesh_paths={"water": "meshes/water.obj"})
        iface = gen.setup["scene"]["initial_interfaces"][0]
        self.assertEqual(iface, {"id": "water", "name": "water", "type": "mesh",
                                 "mesh": {"file": "meshes/water.obj"}})

    def test_collider_invert_only_when_set(self):
        colliders = [
            ColliderSpec(name="tank", lower=(-1, -1, -1), upper=(2, 2, 2), invert=True, mesh_path="meshes/tank.obj"),
            ColliderSpec(name="block", lower=(0, 0, 0), upper=(1, 1, 1), mesh_path="meshes/block.obj"),
        ]
        gen = build_setup([self.fluid()], colliders, Settings())
        bodies = gen.setup["scene"]["bodies"]
        self.assertEqual(bodies[0], {"name": "tank", "mesh": {"file": "meshes/tank.obj"}, "invert": True})
        self.assertNotIn("invert", bodies[1])

    def test_phases_and_interactions(self):
        gen = build_setup([self.fluid(density=1000.0, viscosity=0.001, surface_tension=0.072)], [], Settings())
        self.assertEqual(gen.setup["phases"], {"fluid": {"density": 1000.0, "viscosity": 0.001}})
        self.assertEqual(gen.setup["interactions"], [{"surface_tension": 0.072}])

    def test_duration_from_frames(self):
        gen = build_setup([self.fluid()], [], Settings(duration_s=250 / 24))
        self.assertTrue(math.isclose(gen.setup["time"]["duration"], 250 / 24))

    def test_no_fluid_and_no_inlet_rejected(self):
        with self.assertRaises(MappingError):
            build_setup([], [], Settings())

    def test_multiple_fluids_one_interface_each(self):
        gen = build_setup([self.fluid(), self.fluid(name="water"),
                           FluidSpec(name="Blob", lower=(2, 2, 2), upper=(3, 3, 3))],
                          [], Settings(), fluid_mesh_paths={"Blob": "meshes/Blob.obj"})
        interfaces = gen.setup["scene"]["initial_interfaces"]
        self.assertEqual([i["id"] for i in interfaces], ["water", "water-2", "blob"])
        self.assertEqual([i["type"] for i in interfaces], ["box", "box", "mesh"])
        # The domain covers every fluid.
        self.assertGreaterEqual(gen.domain_upper[0], 3.0)

    def test_fluids_must_share_one_liquid(self):
        with self.assertRaisesRegex(MappingError, "one liquid"):
            build_setup([self.fluid(), self.fluid(name="oil", density=800.0)], [], Settings())

    def test_inlet_only_scene_fills_from_empty(self):
        inlet = mapping.InletSpec(name="tap", lower=(0, 0, 1), upper=(1, 1, 1),
                                  mesh_path="meshes/tap.obj", viscosity=0.002)
        gen = build_setup([], [], Settings(), inlets=[inlet])
        self.assertEqual(gen.setup["scene"]["initial_interfaces"], [])
        self.assertEqual(gen.setup["phases"]["fluid"]["viscosity"], 0.002)
        with self.assertRaisesRegex(MappingError, "one liquid"):
            build_setup([self.fluid()], [], Settings(), inlets=[inlet])

    def test_collider_without_mesh_rejected(self):
        with self.assertRaises(MappingError):
            build_setup([self.fluid()], [ColliderSpec(name="x", lower=(0, 0, 0), upper=(1, 1, 1))], Settings())

    def test_json_serializable(self):
        gen = build_setup([self.fluid()], [], Settings())
        json.dumps(gen.setup)


class TestMotion(unittest.TestCase):
    def test_identity_quat(self):
        self.assertEqual(mapping.blender_quat_to_solver((1.0, 0.0, 0.0, 0.0)), (0.0, 0.0, 0.0, 1.0))

    def test_blender_z_rotation_becomes_solver_y(self):
        # 90 deg about Blender +Z (up) -> 90 deg about solver +Y.
        c, s = math.sqrt(0.5), math.sqrt(0.5)
        self.assertEqual(mapping.blender_quat_to_solver((c, 0.0, 0.0, s)), (0.0, s, 0.0, c))

    def test_motion_keyframes_emitted(self):
        collider = ColliderSpec(
            name="paddle", lower=(-1, -1, -1), upper=(1, 1, 1), mesh_path="meshes/paddle.obj",
            translation_keys=[(0.0, (0.0, 0.0, 0.0)), (0.5, (0.1, 0.2, 0.3))],
            rotation_keys=[(0.0, (0.0, 0.0, 0.0, 1.0)), (0.5, (0.0, 0.0, 0.0, 1.0))],
            rotation_center=(2.0, 0.5, -1.0),
        )
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))],
                          [collider], Settings())
        motion = gen.setup["scene"]["bodies"][0]["motion"]
        self.assertEqual(motion["keyframes"]["translation"]["keys"],
                         [[0.0, 0.0, 0.0, 0.0], [0.5, 0.1, 0.2, 0.3]])
        self.assertEqual(motion["keyframes"]["rotation"]["keys"][1], [0.5, 0.0, 0.0, 0.0, 1.0])
        # Rotation pivots about the object origin, not the solver's world-origin default.
        self.assertEqual(motion["reference"], {"rotation_center": [2.0, 0.5, -1.0]})

    def test_rotation_center_scaled_to_metres(self):
        collider = ColliderSpec(
            name="paddle", lower=(-1, -1, -1), upper=(1, 1, 1), mesh_path="meshes/paddle.obj",
            rotation_keys=[(0.0, (0.0, 0.0, 0.0, 1.0)), (0.5, (0.0, 0.1, 0.0, 0.995))],
            rotation_center=(200.0, 50.0, -100.0),
        )
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))],
                          [collider], Settings(unit_scale=0.01))
        center = gen.setup["scene"]["bodies"][0]["motion"]["reference"]["rotation_center"]
        for got, want in zip(center, (2.0, 0.5, -1.0)):
            self.assertAlmostEqual(got, want)

    def test_rotation_keys_without_center_rejected(self):
        collider = ColliderSpec(
            name="paddle", lower=(-1, -1, -1), upper=(1, 1, 1), mesh_path="meshes/paddle.obj",
            rotation_keys=[(0.0, (0.0, 0.0, 0.0, 1.0)), (0.5, (0.0, 0.1, 0.0, 0.995))],
        )
        with self.assertRaises(MappingError):
            build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))],
                        [collider], Settings())

    def test_translation_only_has_no_reference(self):
        collider = ColliderSpec(
            name="paddle", lower=(-1, -1, -1), upper=(1, 1, 1), mesh_path="meshes/paddle.obj",
            translation_keys=[(0.0, (0.0, 0.0, 0.0)), (0.5, (0.1, 0.0, 0.0))],
        )
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))],
                          [collider], Settings())
        self.assertNotIn("reference", gen.setup["scene"]["bodies"][0]["motion"])


def _y_quat(deg: float) -> tuple:
    h = math.radians(deg) / 2
    return (0.0, math.sin(h), 0.0, math.cos(h))


def _angle_deg(q: tuple) -> float:
    return math.degrees(2 * math.atan2(q[1], q[3]))


class TestRelativeRotationKeys(unittest.TestCase):
    def test_relative_to_first_key(self):
        # Starts rotated 30 deg, turns to 40: keys are 0 -> 10, not 30 -> 40.
        keys = mapping.relative_rotation_keys([(0.0, _y_quat(30)), (0.5, _y_quat(35)), (1.0, _y_quat(40))])
        self.assertEqual([t for t, _ in keys], [0.0, 0.5, 1.0])
        for (_, q), want in zip(keys, (0.0, 5.0, 10.0)):
            self.assertAlmostEqual(_angle_deg(q), want, places=6)

    def test_static_orientation_gives_no_keys(self):
        self.assertEqual(mapping.relative_rotation_keys([(0.0, _y_quat(30)), (1.0, _y_quat(30))]), [])
        self.assertEqual(mapping.relative_rotation_keys([]), [])

    def test_holds_and_returns_keep_every_key(self):
        # Hold, turn, return to the start pose: every sample stays a key.
        angles = (0, 0, 0, 20, 0, 0)
        keys = mapping.relative_rotation_keys([(i / 24, _y_quat(a)) for i, a in enumerate(angles)])
        self.assertEqual(len(keys), len(angles))
        self.assertAlmostEqual(_angle_deg(keys[-1][1]), 0.0, places=6)

    def test_sign_continuity(self):
        # q and -q are the same rotation; keys must not flip hemisphere.
        q = _y_quat(10)
        keys = mapping.relative_rotation_keys([(0.0, (0, 0, 0, 1)), (0.5, q), (1.0, tuple(-v for v in _y_quat(20)))])
        for (_, a), (_, b) in zip(keys, keys[1:]):
            self.assertGreater(sum(x * y for x, y in zip(a, b)), 0.0)

    def test_static_collider_has_no_motion(self):
        collider = ColliderSpec(name="wall", lower=(-1, -1, -1), upper=(1, 1, 1),
                                mesh_path="meshes/wall.obj")
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))],
                          [collider], Settings())
        self.assertNotIn("motion", gen.setup["scene"]["bodies"][0])


class TestInlets(unittest.TestCase):
    def test_inlet_emission(self):
        inlet = mapping.InletSpec(
            name="nozzle", lower=(0, 0, 1), upper=(1, 1, 2), mesh_path="meshes/nozzle.obj",
            max_velocity=0.5, direction=(0.0, 0.0, -1.0),
        )
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), inlets=[inlet])
        self.assertEqual(gen.setup["scene"]["inlets"], [{
            "name": "nozzle",
            "max_velocity": {"type": "constant", "value": 0.5},
            "geometry": {"type": "mesh", "mesh": {"file": "meshes/nozzle.obj"},
                         "direction": [0.0, 0.0, -1.0]},
        }])

    def test_inlet_without_direction_or_flip(self):
        inlet = mapping.InletSpec(name="n", lower=(0, 0, 1), upper=(1, 1, 2), mesh_path="meshes/n.obj")
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), inlets=[inlet])
        self.assertEqual(gen.setup["scene"]["inlets"][0]["geometry"],
                         {"type": "mesh", "mesh": {"file": "meshes/n.obj"}})

    def test_inlet_motion_emission(self):
        inlet = mapping.InletSpec(
            name="nozzle", lower=(0, 0, 1), upper=(1, 1, 2), mesh_path="meshes/nozzle.obj",
            translation_keys=[(0.0, (0.0, 0.0, 0.0)), (0.5, (0.0, 0.0, -0.5))],
            rotation_keys=[(0.0, (0.0, 0.0, 0.0, 1.0))],
            rotation_center=(0.5, 0.5, 1.5),
        )
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), inlets=[inlet])
        motion = gen.setup["scene"]["inlets"][0]["motion"]
        self.assertEqual(motion["keyframes"]["translation"]["keys"],
                         [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, -0.5]])
        self.assertEqual(motion["reference"]["rotation_center"], [0.5, 0.5, 1.5])

    def test_inlet_validation(self):
        base = dict(name="n", lower=(0, 0, 1), upper=(1, 1, 2), mesh_path="meshes/n.obj")
        with self.assertRaises(MappingError):
            build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                        Settings(), inlets=[mapping.InletSpec(**base, max_velocity=0.0)])
        with self.assertRaises(MappingError):
            build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                        Settings(), inlets=[mapping.InletSpec(**base, direction=(0.0, 0.0, 0.0))])


class TestFrameTime(unittest.TestCase):
    def test_default_fps_base(self):
        self.assertEqual(mapping.frame_time(25, 1, 24), 1.0)

    def test_fps_base_scales(self):
        self.assertEqual(mapping.frame_time(25, 1, 24, fps_base=2.0), 2.0)


class TestOutlets(unittest.TestCase):
    def test_outlet_emission(self):
        outlet = mapping.OutletSpec(name="drain", lower=(0, 0, 0), upper=(1, 1, 0),
                                    mesh_path="meshes/drain.obj")
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), outlets=[outlet])
        self.assertEqual(user_outlets(gen), [{
            "name": "drain",
            "geometry": {"type": "mesh", "mesh": {"file": "meshes/drain.obj"}},
            "condition": {"type": "none"},
            "particles": {"mode": "remove"},
        }])

    def test_prescribed_outflow_emission(self):
        outlet = mapping.OutletSpec(name="drain", lower=(0, 0, 0), upper=(1, 1, 0),
                                    mesh_path="meshes/drain.obj",
                                    mode="prescribed_outflow", volume_rate=0.002)
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), outlets=[outlet])
        self.assertEqual(user_outlets(gen), [{
            "name": "drain",
            "geometry": {"type": "mesh", "mesh": {"file": "meshes/drain.obj"}},
            "condition": {"type": "prescribed_outflow",
                          "volume_rate": {"type": "constant", "value": 0.002}},
        }])

    def test_outlet_without_mesh_rejected(self):
        with self.assertRaises(MappingError):
            build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                        Settings(), outlets=[mapping.OutletSpec(name="d", lower=(0, 0, 0), upper=(1, 1, 0))])

    def test_orifice_emission(self):
        outlet = mapping.OutletSpec(name="port", lower=(0, 0, 0), upper=(1, 1, 0),
                                    mesh_path="meshes/port.obj", mode="orifice",
                                    orifice_area=2e-4, orifice_discharge_coefficient=0.6,
                                    orifice_line_pressure=-50.0)
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), outlets=[outlet])
        self.assertEqual(user_outlets(gen), [{
            "name": "port",
            "geometry": {"type": "mesh", "mesh": {"file": "meshes/port.obj"}},
            "condition": {"type": "orifice", "orifice": {
                "area": 2e-4, "discharge_coefficient": 0.6, "law": "torricelli",
                "flow": "outflow",
                "line_pressure": {"type": "constant", "value": -50.0}}},
            "particles": {"mode": "remove"},
        }])

    def test_orifice_validation(self):
        fluid = [FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))]
        base = dict(name="p", lower=(0, 0, 0), upper=(1, 1, 0),
                    mesh_path="meshes/p.obj", mode="orifice")
        for bad in (dict(orifice_area=0.0), dict(orifice_area=1e-4, orifice_discharge_coefficient=1.5)):
            with self.assertRaises(MappingError):
                build_setup(fluid, [], Settings(), outlets=[mapping.OutletSpec(**base, **bad)])

    def test_plane_outlet_emission(self):
        outlet = mapping.OutletSpec(
            name="skimmer", lower=(-1, -1, 0.5), upper=(1, 1, 1.5), geometry="plane",
            center=(0.0, 0.0, 1.0), normal=(0.0, 0.0, 1.0), tangent=(1.0, 0.0, 0.0),
            half_extents=(1.0, 0.5),
        )
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [],
                          Settings(), outlets=[outlet])
        self.assertEqual(user_outlets(gen), [{
            "name": "skimmer",
            "geometry": {"type": "plane", "center": [0.0, 0.0, 1.0],
                         "normal": [0.0, 0.0, 1.0], "tangent": [1.0, 0.0, 0.0],
                         "half_extents": [1.0, 0.5]},
            "condition": {"type": "none"},
            "particles": {"mode": "remove"},
        }])

    def test_plane_outlet_validation(self):
        fluid = [FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))]
        base = dict(name="p", lower=(0, 0, 0), upper=(1, 1, 1), geometry="plane",
                    center=(0.0, 0.0, 0.5), normal=(0.0, 0.0, 1.0),
                    tangent=(1.0, 0.0, 0.0), half_extents=(0.5, 0.5))
        with self.assertRaises(MappingError):  # plane is disposal only
            build_setup(fluid, [], Settings(), outlets=[mapping.OutletSpec(**base, mode="orifice")])
        with self.assertRaises(MappingError):  # zero half extent
            build_setup(fluid, [], Settings(),
                        outlets=[mapping.OutletSpec(**{**base, "half_extents": (0.0, 0.5)})])


class TestDeformingCollider(unittest.TestCase):
    TRI = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    def spec(self, keys):
        return ColliderSpec(name="flag", lower=(0, 0, 0), upper=(1, 1, 1),
                            deform_keys=keys, deform_indices=[0, 1, 2])

    def test_one_tent_weighted_target_per_key(self):
        water = FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))
        raised = [[x, y + 0.5, z] for x, y, z in self.TRI]
        gen = build_setup([water], [self.spec([(0.0, self.TRI), (0.5, raised), (1.0, self.TRI)])], Settings())
        body, = gen.setup["scene"]["bodies"]
        # Inline: the OBJ loader reorders vertices, which would scramble the targets.
        self.assertEqual(body["mesh"], {"positions": self.TRI, "indices": [0, 1, 2]})
        targets = body["motion"]["deformation"]["morph_targets"]
        self.assertEqual([t["positions"] for t in targets], [raised, self.TRI])
        self.assertEqual([t["weight"]["keyframes"] for t in targets],
                         [[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], [[0.5, 0.0], [1.0, 1.0]]])
        # Volume conservation stays on; the solver's auto mode would drop it.
        self.assertEqual(gen.setup["flip"]["density_projection"], {"mode": "on"})
        self.assertNotIn("density_projection", build_setup([water], [], Settings()).setup["flip"])

    def test_bad_keys_rejected(self):
        for keys in ([(0.0, self.TRI)], [(0.0, self.TRI), (0.0, self.TRI)], [(0.0, self.TRI), (1.0, self.TRI[:2])]):
            with self.assertRaises(MappingError):
                mapping.deforming_body(self.spec(keys))


class TestDomainObject(unittest.TestCase):
    def fluid(self, lower=(0.0, 0.0, 0.0), upper=(1.0, 1.0, 1.0)):
        return FluidSpec(name="water", lower=lower, upper=upper)

    def test_explicit_domain_sets_region_and_spacing(self):
        box = ((-1.0, -2.0, 0.0), (3.0, 2.0, 2.0))  # Blender units
        gen = build_setup([self.fluid()], [], Settings(resolution_cells=40, domain=box))
        # solver = (x, z, -y), no cell margin around an explicit domain.
        self.assertEqual(gen.domain_lower, (-1.0, 0.0, -2.0))
        self.assertEqual(gen.domain_upper, (3.0, 2.0, 2.0))
        self.assertTrue(math.isclose(gen.spacing, 4.0 / 40))

    def test_collider_may_extend_past_domain_but_fluid_may_not(self):
        box = ((-1.0, -1.0, -1.0), (2.0, 2.0, 2.0))
        floor = ColliderSpec(name="floor", lower=(-9, -9, -1), upper=(9, 9, 0), mesh_path="m.obj")
        build_setup([self.fluid()], [floor], Settings(domain=box))
        with self.assertRaisesRegex(MappingError, "outside the Domain object: water"):
            build_setup([self.fluid(upper=(3.0, 1.0, 1.0))], [], Settings(domain=box))

    def test_open_far_sides_lie_on_cell_faces(self):
        """Or the solver silently drops its volume-conserving projection."""
        box = ((0.0, -1.0, 0.0), (3.22, 0.0, 1.0))  # MARIN tank: 57.14 cells high
        top_open = frozenset(mapping.DOMAIN_FACES) - {"y_max"}
        tank = build_setup([self.fluid(lower=(0, -1, 0), upper=(1, 0, 0.5))], [],
                           Settings(resolution_cells=184, domain=box, closed_faces=top_open))
        cells = [(hi - lo) / tank.spacing for lo, hi in zip(tank.domain_lower, tank.domain_upper)]
        self.assertTrue(math.isclose(cells[1], 58.0, abs_tol=1e-9), cells)
        self.assertEqual((tank.domain_upper[0], tank.domain_upper[2]), (3.22, 1.0))  # walls stay put
        auto = build_setup([self.fluid(upper=(1.0, 0.37, 0.81))], [], Settings(resolution_cells=50))
        for lo, hi in zip(auto.domain_lower, auto.domain_upper):
            cells = (hi - lo) / auto.spacing
            self.assertTrue(math.isclose(cells, round(cells), abs_tol=1e-9), cells)

    def test_mixed_closed_and_open_faces(self):
        floor = mapping.BLENDER_TO_SOLVER_FACE["z_min"]
        self.assertEqual(floor, "y_min")
        gen = build_setup([self.fluid()], [], Settings(closed_faces=frozenset({floor})))
        self.assertEqual(gen.setup["boundaries"], [{"face": "y_min", "type": "wall"}])
        open_faces = sorted(o["geometry"]["face"] for o in gen.setup["scene"]["outlets"])
        self.assertEqual(open_faces, sorted(set(mapping.DOMAIN_FACES) - {"y_min"}))
        with self.assertRaisesRegex(MappingError, "unknown domain faces"):
            build_setup([self.fluid()], [], Settings(closed_faces=frozenset({"floor"})))

    def test_blender_faces_map_to_solver_faces(self):
        # Blender +Y points into the screen = solver -Z; Blender Z is up = solver Y.
        self.assertEqual(mapping.BLENDER_TO_SOLVER_FACE["y_max"], "z_min")
        self.assertEqual(mapping.BLENDER_TO_SOLVER_FACE["z_max"], "y_max")
        self.assertEqual(sorted(mapping.BLENDER_TO_SOLVER_FACE.values()), sorted(mapping.DOMAIN_FACES))


class TestFluidVelocity(unittest.TestCase):
    def test_velocity_rule_per_fluid(self):
        moving = FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1), velocity=(1.0, 0.0, -2.0))
        resting = FluidSpec(name="pool", lower=(2, 0, 0), upper=(3, 1, 1))
        gen = build_setup([moving, resting], [], Settings())
        self.assertEqual(gen.setup["initial"], {
            "interface_rules": [{"interface": "water", "state": {"velocity": [1.0, 0.0, -2.0]}}],
        })

    def test_rest_fluid_has_no_initial_block(self):
        gen = build_setup([FluidSpec(name="water", lower=(0, 0, 0), upper=(1, 1, 1))], [], Settings())
        self.assertNotIn("initial", gen.setup)


class TestWriteObj(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.obj")
            write_obj(path, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
            lines = open(path).read().splitlines()
            self.assertEqual(lines[0], "v 0 0 0")
            self.assertEqual(lines[-1], "f 1 2 3")

    def test_bad_indices_rejected(self):
        with self.assertRaises(MappingError):
            write_obj(os.devnull, [(0, 0, 0)], [0, 1, 2])
        with self.assertRaises(MappingError):
            write_obj(os.devnull, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1])


if __name__ == "__main__":
    unittest.main()
