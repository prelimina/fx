#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the installable extension zip.

  python tools/build_zip.py                      add-on only, any platform
  python tools/build_zip.py --engine ENGINE.zip  add-on and engine, one platform

An engine package is a zip of the engine library, the libraries it needs and
their licences, with an ``engine.json`` naming its ``version`` and
``platform``. Its files go to ``liquidizer/lib/`` unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = os.path.join(ROOT, "liquidizer")
ENGINE_LICENCE = os.path.join(ROOT, "docs", "ENGINE_LICENSE.md")
DEFAULT_OUT = os.path.join(ROOT, "dist")
PLATFORMS = ("windows-x64", "linux-x64", "macos-arm64")


def _replace_line(text: str, key: str, value: str) -> str:
    text, count = re.subn(rf"^{key}\s*=.*$", lambda _m: f"{key} = {value}", text, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"blender_manifest.toml must have one {key} line")
    return text


def read_manifest() -> str:
    with open(os.path.join(PACKAGE_DIR, "blender_manifest.toml"), encoding="utf-8") as fh:
        return fh.read()


def read_version() -> str:
    return re.search(r'^version\s*=\s*"([^"]+)"', read_manifest(), re.MULTILINE).group(1)


def bundle_manifest(platform: str) -> str:
    """The manifest of a zip that contains the engine: for that platform only,
    so Blender refuses it elsewhere, and naming the engine's own licence."""
    text = _replace_line(read_manifest(), "platforms", json.dumps([platform]))
    return _replace_line(text, "license", json.dumps(
        ["SPDX:GPL-3.0-or-later", "SPDX:MIT", "LicenseRef-Liquidizer-Engine-Licence"]))


def package_files() -> list[str]:
    """Paths of the add-on's own files, relative to the package."""
    found = []
    for folder, folders, names in os.walk(PACKAGE_DIR):
        folders[:] = sorted(d for d in folders if d not in ("__pycache__", "lib"))
        found += [os.path.relpath(os.path.join(folder, n), PACKAGE_DIR).replace(os.sep, "/")
                  for n in sorted(names) if n.endswith(".py") or n in ("blender_manifest.toml", "LICENSE", "logo.png")]
    return found


def build(engine: str | None = None, out_dir: str = DEFAULT_OUT) -> str:
    name = f"liquidizer-{read_version()}"
    manifest = read_manifest()
    libraries: dict[str, bytes] = {}
    if engine:
        with zipfile.ZipFile(engine) as zf:
            platform = json.loads(zf.read("engine.json"))["platform"]
            if platform not in PLATFORMS:
                raise SystemExit(f"{engine}: unknown platform {platform!r}")
            for info in zf.infolist():
                if info.filename.startswith("/") or "\\" in info.filename or ".." in info.filename.split("/"):
                    raise SystemExit(f"{engine}: unsafe path {info.filename!r}")
                libraries[info.filename] = zf.read(info)
        with open(ENGINE_LICENCE, "rb") as fh:
            if libraries.get("LICENSE.md") != fh.read():
                raise SystemExit(f"{engine}: its LICENSE.md is not docs/ENGINE_LICENSE.md, the terms users are shown")
        manifest = bundle_manifest(platform)
        name += f"-{platform}"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for relative in package_files():
            if relative == "blender_manifest.toml":
                zf.writestr(f"liquidizer/{relative}", manifest)
            else:
                zf.write(os.path.join(PACKAGE_DIR, relative), f"liquidizer/{relative}")
        zf.write(os.path.join(ROOT, "LICENSE"), "liquidizer/LICENSE")
        for filename, data in libraries.items():
            zf.writestr(f"liquidizer/lib/{filename}", data)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", help="engine package to include")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    path = build(args.engine, args.out)
    print(f"Wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
