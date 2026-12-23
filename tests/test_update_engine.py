"""Tests of tools/update_engine.py (no Blender, no GPU).

Run: python -m pytest tests/test_update_engine.py -q
"""

import hashlib
import json
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import update_engine  # noqa: E402


@pytest.fixture
def root(tmp_path):
    (tmp_path / "liquidizer").mkdir()
    (tmp_path / "liquidizer" / "blender_manifest.toml").write_text(
        'schema_version = "1.0.0"\nversion = "0.1.9"\nblender_version_min = "4.3.0"\n', encoding="utf-8")
    (tmp_path / "engine.json").write_text('{"version": "", "sha256": {}}', encoding="utf-8")
    return tmp_path


def package(root, version, platform):
    path = root / f"{version}-{platform}.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("engine.json", json.dumps({"version": version, "platform": platform}))
    return str(path)


def manifest_version(root):
    return (root / "liquidizer" / "blender_manifest.toml").read_text(encoding="utf-8").splitlines()[1]


def test_pins_every_platform_and_raises_the_version(root):
    first = [package(root, "1.0.0", p) for p in ("windows-x64", "linux-x64")]
    assert update_engine.update(first, str(root)) == "1.0.0"
    pinned = json.loads((root / "engine.json").read_text(encoding="utf-8"))
    with open(first[0], "rb") as fh:
        assert pinned["sha256"]["windows-x64"] == hashlib.sha256(fh.read()).hexdigest()
    assert set(pinned["sha256"]) == {"windows-x64", "linux-x64"}
    assert manifest_version(root) == 'version = "0.1.9"'  # never released
    update_engine.update([package(root, "1.0.1", "windows-x64")], str(root))
    assert manifest_version(root) == 'version = "0.1.10"'
    with pytest.raises(SystemExit, match="pinned already"):
        update_engine.update([package(root, "1.0.1", "windows-x64")], str(root))


def test_refuses_mixed_packages(root):
    with pytest.raises(SystemExit, match="different versions"):
        update_engine.update([package(root, "1.0.0", "windows-x64"), package(root, "1.0.1", "linux-x64")], str(root))
    assert json.loads((root / "engine.json").read_text(encoding="utf-8"))["version"] == ""
