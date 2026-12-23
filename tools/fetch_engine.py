#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Download the engine packages that ``engine.json`` pins.

  python tools/fetch_engine.py           this platform's, unpacked into
                                         liquidizer/lib/ to run from source
  python tools/fetch_engine.py --all     every platform's zip, into build/engine/

They are assets of this repository's ``engine-<version>`` releases. A download
whose SHA-256 differs from the pinned one is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASES = "https://github.com/prelimina/fx/releases/download"
HERE = {"win32": "windows-x64", "darwin": "macos-arm64"}.get(sys.platform, "linux-x64")


def pinned() -> tuple[str, dict[str, str]]:
    with open(os.path.join(ROOT, "engine.json"), encoding="utf-8") as fh:
        pin = json.load(fh)
    if not pin["version"] or not pin["sha256"]:
        raise SystemExit("engine.json names no engine release yet")
    return pin["version"], pin["sha256"]


def fetch(version: str, target: str, sha256: str, out_dir: str) -> str:
    name = f"liquidizer-engine-{version}-{target}.zip"
    path = os.path.join(out_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isfile(path):
        print(f"Downloading {name}")
        urllib.request.urlretrieve(f"{RELEASES}/engine-{version}/{name}", path + ".part")
        os.replace(path + ".part", path)
    with open(path, "rb") as fh:
        found = hashlib.sha256(fh.read()).hexdigest()
    if found != sha256:
        os.remove(path)
        raise SystemExit(f"{name}: SHA-256 is {found}, engine.json pins {sha256}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    version, digests = pinned()
    downloads = os.path.join(ROOT, "build", "engine")
    if args.all:
        for target, sha256 in digests.items():
            print(fetch(version, target, sha256, downloads))
        return 0
    if HERE not in digests or (HERE == "macos-arm64" and platform.machine() != "arm64"):
        raise SystemExit(f"engine {version} has no package for this computer")
    with zipfile.ZipFile(fetch(version, HERE, digests[HERE], downloads)) as zf:
        zf.extractall(os.path.join(ROOT, "liquidizer", "lib"))
    print("Unpacked into liquidizer/lib")
    return 0


if __name__ == "__main__":
    sys.exit(main())
