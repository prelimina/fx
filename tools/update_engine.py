#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pin a new engine: its packages' version and SHA-256 go into ``engine.json``,
and the add-on's version goes up by one patch so Blender offers the update.

  python tools/update_engine.py ENGINE.zip [ENGINE.zip ...]

One package per platform, all of the same version, which is printed. The first
engine keeps the add-on's version: nothing has been released with it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pin(packages: list[str]) -> dict:
    versions, digests = set(), {}
    for path in packages:
        with zipfile.ZipFile(path) as zf:
            identity = json.loads(zf.read("engine.json"))
        if identity["platform"] in digests:
            raise SystemExit(f"two packages for {identity['platform']}")
        versions.add(identity["version"])
        with open(path, "rb") as fh:
            digests[identity["platform"]] = hashlib.sha256(fh.read()).hexdigest()
    if len(versions) != 1:
        raise SystemExit(f"the packages have different versions: {sorted(versions)}")
    return {"version": versions.pop(), "sha256": digests}


def update(packages: list[str], root: str = ROOT) -> str:
    pinned = pin(packages)
    path = os.path.join(root, "engine.json")
    with open(path, encoding="utf-8") as fh:
        current = json.load(fh)
    if current == pinned:
        raise SystemExit(f"engine {pinned['version']} is pinned already")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(pinned, indent=2) + "\n")
    if current["version"]:
        path = os.path.join(root, "liquidizer", "blender_manifest.toml")
        with open(path, encoding="utf-8") as fh:
            manifest, count = re.subn(
                r'^version = "(\d+\.\d+)\.(\d+)"$', lambda m: f'version = "{m[1]}.{int(m[2]) + 1}"',
                fh.read(), flags=re.MULTILINE)
        if count != 1:
            raise SystemExit("blender_manifest.toml must have one version X.Y.Z")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(manifest)
    return pinned["version"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(update(sys.argv[1:]))
