#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 PLASMICA d.o.o.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the site that makes a release installable from inside Blender.

  python tools/build_repository.py PACKAGES_DIR SITE_DIR

Blender (``$BLENDER``, or ``blender`` on the PATH) writes the index of the
packages; it is published on GitHub Pages while the packages stay release
assets, so the index points there. A Blender that has the repository offers
each new release as an update. The page has a link to drag into Blender.
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
from urllib.parse import urlencode

RELEASES = "https://github.com/prelimina/fx/releases/download"
SITE = "https://prelimina.github.io/fx"
SYSTEMS = {"windows-x64": "Windows", "linux-x64": "Linux", "macos-arm64": "macOS (Apple silicon)"}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} for Blender</title>
<style>
body {{ font: 17px/1.6 system-ui, sans-serif; max-width: 40rem; margin: 4rem auto; padding: 0 1.25rem;
       background: #000; color: #f3efe6; }}
h1 {{ font: 500 2.6rem/1.1 Georgia, serif; }}
a {{ color: #ff8a65; }}
.drag {{ display: inline-block; margin: 0 .5rem .75rem 0; padding: .6rem 1.1rem; border: 1px solid #ff8a65;
         border-radius: 2rem; text-decoration: none; }}
code {{ background: #1c1a18; padding: .15rem .4rem; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<h1>{name}</h1>
<p>{tagline}. Version {version}, for Blender {blender} or newer.</p>
<p>Drag the button for your system into Blender:</p>
<p>{links}</p>
<p>Or add the repository yourself in <em>Edit &gt; Preferences &gt; Get Extensions &gt; Repositories</em>:<br>
<code>{site}/index.json</code></p>
<p><a href="https://github.com/prelimina/fx">Source code and manual</a> ·
<a href="https://github.com/prelimina/fx#full-version">Full version</a></p>
</body>
</html>
"""


def write_site(index: dict, site_dir: str) -> None:
    packages = index["data"]
    if not packages:
        raise SystemExit("no packages")
    links = []
    for package in packages:
        [system] = package["platforms"]
        name = package["archive_url"].rsplit("/", 1)[-1]
        package["archive_url"] = f"{RELEASES}/v{package['version']}/{name}"
        # The query tells Blender which repository the package belongs to.
        query = urlencode({"repository": f"{SITE}/index.json", "platforms": system,
                           "blender_version_min": package["blender_version_min"]})
        links.append(f'<a class="drag" href="{html.escape(package["archive_url"])}?{html.escape(query)}">'
                     f"{SYSTEMS[system]}</a>")
    os.makedirs(site_dir, exist_ok=True)
    with open(os.path.join(site_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    first = packages[0]
    with open(os.path.join(site_dir, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(PAGE.format(name=html.escape(first["name"]), tagline=html.escape(first["tagline"]), version=first["version"],
                             blender=first["blender_version_min"], links="\n".join(links), site=SITE))


def main(packages_dir: str, site_dir: str) -> int:
    subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "--command",
                    "extension", "server-generate", f"--repo-dir={os.path.abspath(packages_dir)}"], check=True)
    with open(os.path.join(packages_dir, "index.json"), encoding="utf-8") as fh:
        write_site(json.load(fh), site_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
