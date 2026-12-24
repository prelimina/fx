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
import shutil
import subprocess
import sys
from urllib.parse import urlencode

RELEASES = "https://github.com/prelimina/fx/releases/download"
SITE = "https://prelimina.github.io/fx"
ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "site")
SYSTEMS = {"windows-x64": "Windows", "linux-x64": "Linux", "macos-arm64": "macOS (Apple silicon)"}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} for Blender</title>
<link rel="icon" href="logo.svg">
<meta name="description" content="{tagline}">
<meta property="og:title" content="{name} for Blender">
<meta property="og:description" content="{tagline}">
<meta property="og:image" content="{site}/hero.jpg">
<meta name="twitter:card" content="summary_large_image">
<style>
@font-face {{ font-family: Fraunces; src: url(Fraunces-Soft.woff2); font-weight: 100 900; }}
@font-face {{ font-family: Quicksand; src: url(Quicksand-Variable.ttf); font-weight: 300 700; }}
body {{ font: 500 17px/1.6 Quicksand, system-ui, sans-serif; margin: 0; background: #f4f4f4; color: #292929; }}
header {{ background: #000; color: #f4f4f4; padding-bottom: 1.5rem; }}
video {{ display: block; width: 100%; max-width: 80rem; aspect-ratio: 5 / 2; margin: 0 auto;
         object-fit: cover; object-position: 50% 82%; mask-composite: intersect;
         mask-image: linear-gradient(90deg, transparent, #000 9% 91%, transparent), linear-gradient(#000 80%, transparent); }}
header div, main {{ max-width: 40rem; margin: 0 auto; padding: 0 1.25rem; }}
header img {{ width: 6rem; margin-left: -.7rem; }}
h1 {{ font: 360 3.4rem/1.1 Fraunces, Georgia, serif; margin: 0 0 .5rem; }}
main {{ padding: 1.5rem 1.25rem 4rem; }}
a {{ color: #a84e46; }}
.drag {{ display: inline-block; margin: 0 .5rem .75rem 0; padding: .6rem 1.4rem; border-radius: 6px;
         background: #000; color: #f4f4f4; font-weight: 700; text-decoration: none; }}
code {{ background: #e4e4e4; padding: .15rem .4rem; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<header>
<video src="hero.mp4" poster="hero.jpg" autoplay muted loop playsinline
aria-label="A wave crashes through glowing letters that spell Liquidizer"></video>
<div>
<img src="logo.svg" alt="">
<h1>{name}</h1>
<p>{tagline}. Version {version}, for Blender {blender} or newer.</p>
</div></header>
<main>
<p>Free during the alpha, for your own and for paid work. Everything you publish that was made with it must
mention Liquidizer: see the <a href="https://github.com/prelimina/fx/blob/main/docs/ENGINE_LICENSE.md">licence</a>,
which you accept by installing.</p>
<p>Drag the button for your system into Blender:</p>
<p>{links}</p>
<p>Or add the repository yourself in <em>Edit &gt; Preferences &gt; Get Extensions &gt; Repositories</em>:<br>
<code>{site}/index.json</code></p>
<p>Tick <em>Check for Updates on Startup</em> when Blender adds the repository, and it tells you about new versions.</p>
<p>The film above was simulated with {name} inside its particle limit, in under four minutes on an RTX 5070 Ti,
and rendered in Blender.</p>
<p><a href="https://github.com/prelimina/fx">Source code and manual</a> ·
<a href="https://github.com/prelimina/fx#alpha">About the alpha</a></p>
</main>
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
    shutil.copytree(ASSETS, site_dir, dirs_exist_ok=True)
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
