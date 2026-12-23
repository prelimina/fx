"""Tests of tools/build_zip.py (no Blender, no GPU).

Run: python -m pytest tests/test_build_zip.py -q
"""

import json
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import build_zip  # noqa: E402


def engine_package(folder, platform="linux-x64", **extra):
    path = os.path.join(folder, "engine.zip")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("engine.json", json.dumps({"version": "1.2.3", "platform": platform}))
        zf.writestr("libliquidizer_engine.so", b"engine")
        with open(build_zip.ENGINE_LICENCE, "rb") as fh:
            files = {"LICENSE.md": fh.read(), **extra}
        for name, data in files.items():
            zf.writestr(name, data)
    return path


def test_addon_only(tmp_path):
    path = build_zip.build(out_dir=str(tmp_path))
    assert os.path.basename(path) == f"liquidizer-{build_zip.read_version()}.zip"
    names = zipfile.ZipFile(path).namelist()
    assert {"liquidizer/blender_manifest.toml", "liquidizer/__init__.py", "liquidizer/host/main.py",
            "liquidizer/LICENSE", "liquidizer/logo.png"} <= set(names)
    assert all(n.startswith("liquidizer/") for n in names)
    assert not any("__pycache__" in n or "/lib/" in n or "tests" in n for n in names)


def test_with_engine(tmp_path):
    path = build_zip.build(engine_package(str(tmp_path)), str(tmp_path))
    assert path.endswith("-linux-x64.zip")
    with zipfile.ZipFile(path) as zf:
        assert zf.read("liquidizer/lib/libliquidizer_engine.so") == b"engine"
        manifest = zf.read("liquidizer/blender_manifest.toml").decode()
    lines = manifest.splitlines()
    assert 'platforms = ["linux-x64"]' in lines
    assert sum(line.startswith("license = ") and "LicenseRef-Liquidizer-Engine-Licence" in line for line in lines) == 1


def test_refuses_an_unknown_platform(tmp_path):
    with pytest.raises(SystemExit, match="unknown platform"):
        build_zip.build(engine_package(str(tmp_path), "amiga"), str(tmp_path))


def test_refuses_an_engine_under_other_terms(tmp_path):
    with pytest.raises(SystemExit, match="ENGINE_LICENSE.md"):
        build_zip.build(engine_package(str(tmp_path), **{"LICENSE.md": b"other terms"}), str(tmp_path))


def test_refuses_unsafe_paths(tmp_path):
    with pytest.raises(SystemExit, match="unsafe path"):
        build_zip.build(engine_package(str(tmp_path), **{"../evil.py": b""}), str(tmp_path))
