"""Tests of tools/build_repository.py (no Blender).

Run: python -m pytest tests/test_build_repository.py -q
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import build_repository  # noqa: E402


def test_site_points_at_the_release(tmp_path):
    index = {"version": "v1", "blocklist": [], "data": [{
        "id": "liquidizer", "name": "Liquidizer", "tagline": "Liquid & more", "version": "1.2.3", "blender_version_min": "4.3.0",
        "platforms": [system], "archive_url": f"./liquidizer-1.2.3-{system}.zip",
        "archive_size": 1, "archive_hash": "sha256:0"} for system in ("windows-x64", "linux-x64")]}
    build_repository.write_site(index, str(tmp_path))
    written = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    url = "https://github.com/prelimina/fx/releases/download/v1.2.3/liquidizer-1.2.3-windows-x64.zip"
    assert written["data"][0]["archive_url"] == url
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert f"{url}?repository=https%3A%2F%2Fprelimina.github.io%2Ffx%2Findex.json&amp;platforms=windows-x64" in page
    assert "Liquid &amp; more" in page and "<h1>Liquidizer</h1>" in page
    assert "ENGINE_LICENSE.md" in page
    assert all((tmp_path / name).is_file() for name in re.findall(r'(?:src="|url\()([^")]+)', page))
