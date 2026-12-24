<a href="https://prelimina.github.io/fx"><img src="docs/site/hero.jpg" alt="A wave crashes through glowing letters that spell Liquidizer"></a>

# Liquidizer

GPU liquid simulation for Blender, with up to 1 million particles. Tag objects as liquid, walls, inflows and
outflows, bake, and render: the add-on sends the scene to the
[Prelimina](https://prelimina.com) FLIP engine and brings the liquid's surface
back as a mesh, with velocities for motion blur.

- **One simulation setting**, the resolution. Time steps, the simulated region
  and gravity follow from the scene.
- **Live preview**: scrub the timeline and watch the liquid move, without baking.
- **Animated and deforming colliders**: keyframes, armatures, shape keys, cloth.
- **Spray**: torn-apart liquid becomes fine droplets.
- **Bakes that survive crashes**: every finished frame plays back, and *Resume
  Bake* continues where the last one stopped.
- **Alembic**: render farms need neither the add-on nor a GPU for the liquid.

> **Status:** alpha, for Windows. [Install it](https://prelimina.github.io/fx).

## Requirements

Blender 4.3 or newer, on Windows or Linux with a Vulkan GPU, or on a Mac with
Apple silicon. The first releases are for Windows; Linux and Mac follow.

## Install

Releases are published as a Blender extension repository, so Blender installs
and updates the add-on itself:

1. Open <https://prelimina.github.io/fx> and drag the button for your system
   into Blender, or
2. add `https://prelimina.github.io/fx/index.json` in *Edit > Preferences > Get
   Extensions > Repositories > Add Remote Repository* and install Liquidizer from
   the list.

**Updates.** Tick *Check for Updates on Startup* when Blender adds the repository.
Blender then tells you when a new version is out, and *Install Available Updates*
in the menu of *Get Extensions* installs it.

## First simulation

*Add > Liquidizer > Quick Setup: Dam Break*, then **Bake Cache** in the
**Liquidizer** tab of the sidebar (N). Play the timeline. The first bake on a
computer, and after an update, first optimizes Liquidizer for its graphics card;
a progress bar shows how far it is.

## Use

**Roles.** Select a mesh and set its role in the sidebar:

| Role | Meaning |
|---|---|
| Fluid | Its closed interior is liquid at the first frame, with an optional initial velocity. Any number of them, or none if inlets fill the scene |
| Collider | A solid. *Invert (container)* makes it a tank: solid outside, liquid inside |
| Inlet | A surface that emits liquid, along its normals or a direction you set |
| Outlet | A surface that removes liquid: everything that reaches it, a fixed volume rate, or through an orifice |
| Domain | Optional box that sets the simulated region; each side can be a wall |

All Fluids and Inlets are one liquid, so their density, viscosity and surface
tension must match. Fluids, Inlets, Outlets and the Domain show as wireframes
and stay out of renders. Fluids, Outlets and the Domain are static; Inlets can
move and rotate; Colliders can also change shape, as long as their vertices and
faces stay the same.

**Region.** Without a Domain object, the region is the bounding box of the
tagged objects plus three cells, and it is open: liquid that reaches its edge
leaves the scene. Put liquid in a container to keep it. The *Resolution* counts
cells along the longest edge. Leave a little room between liquid and open sides.

**Bake.** Frames go to the cache folder (`//liquidizer_cache` beside the .blend
by default). Esc or *Stop Bake* ends a bake after the current frame, and
*Resume Bake* continues it unless the scene changed.

**Live preview.** *Start Live Preview* simulates as you move along the timeline.
*Show particles* overlays the particles.

**Render.** The liquid is the `LiquidizerCache` object, with a clear-water
material you can edit. It is a closed volume whose faces lie on the container,
so hide the container or make it glass. *Render from Alembic* plays the bake
through Blender's own Alembic cache instead, for render farms and other programs.

**Limits.** One liquid, with no simulated air, foam or bubbles.

## Alpha

Liquidizer is in alpha and free, for your own and for paid work. Expect rough
edges, and tell us about them in the [issues](https://github.com/prelimina/fx/issues).
The [engine's licence](docs/ENGINE_LICENSE.md) has two conditions:

- **Credit.** Everything you publish that was made with it must mention
  Liquidizer: "Made with Liquidizer" in the credits, caption or description.
- **Limit.** A simulation has up to 1,000,000 particles.

A paid licence for larger simulations is planned for later.

## How it works

```
Blender ── liquidizer/ (this add-on) ──pipes── liquidizer/host/ ── engine library
```

The engine is closed source and never runs inside Blender. The add-on starts a
small host program, which loads the engine and answers requests over a pair of
pipes ([wire.py](liquidizer/host/wire.py) describes the messages). If the engine
or the GPU driver crashes, Blender reports it and carries on.

| File | Purpose |
|---|---|
| `liquidizer/mapping.py` | Scene to engine setup, without `bpy` |
| `liquidizer/scene_io.py` | Collects tagged objects, exports their meshes |
| `liquidizer/bridge.py`, `worker.py` | Starts the host, and the thread that talks to it |
| `liquidizer/host/` | The host program |
| `liquidizer/operators.py`, `live.py` | Bakes and Alembic; live preview |
| `liquidizer/playback.py`, `cache_io.py` | The frame cache and what shows it |
| `liquidizer/spray.py` | Droplets |

## Develop

Issues and pull requests are welcome. Neither the engine nor a GPU is needed for
most changes: `tests/stub_engine.c` stands in for the engine and runs everything
around it.

```bash
python -m pip install numpy pytest
python -m pytest tests -q                       # no Blender
python tests/run_blender_tests.py --stub        # Blender, no GPU; needs a C compiler
```

`python tools/fetch_engine.py` downloads the released engine into
`liquidizer/lib/`, to run the add-on from source. The tests that look at the
liquid need it too, and a GPU:

```bash
LIQUIDIZER_ENGINE=liquidizer/lib/libliquidizer_engine.so python tests/run_blender_tests.py --jobs 1
```

With *Developer Extras* on in Blender's preferences, *Edit > Operator Search* also
finds *Generate Setup JSON*, which writes the file the engine reads, and *Validate
Setup*, which has the engine check it without a GPU.

Set `BLENDER` if Blender is not on the PATH. `python tools/build_zip.py` makes a
zip without the engine for *Install from Disk*.

**Release.** Raise `version` in `liquidizer/blender_manifest.toml` on `main`. The
release workflow then packages the add-on for each platform with the engine pinned
in `engine.json`, publishes a GitHub release, and updates the extension
repository, where users' Blender finds the new version. A change to `docs/site/` or
`tools/build_repository.py` only updates the install page.

**Engine updates.** Each Prelimina release, or a build in between, makes a new
engine, runs these tests with it on a GPU, uploads it here as an `engine-<version>` release, and opens a
pull request made with `tools/update_engine.py`, which pins the engine and raises
the add-on's version. Merging it is the release.

## Licence

The add-on is free software under the [GNU GPL, version 3 or later](LICENSE).
The host program in `liquidizer/host/` and `tests/stub_engine.c` are under the
[MIT licence](liquidizer/host/LICENSE).

The engine is a separate, closed-source program by PLASMICA d.o.o. Released
packages include it under the [Liquidizer Engine Licence](docs/ENGINE_LICENSE.md),
which lets you use it for free if you credit Liquidizer.

The logo (`liquidizer/logo.png`, `docs/site/logo.svg`) is PLASMICA's trademark and
not covered by these licences: a modified version of the add-on needs its own. Feel
free to use the film and picture in `docs/site/` when you write about Liquidizer. The
fonts in `docs/site/` are under the SIL Open Font License beside them.
