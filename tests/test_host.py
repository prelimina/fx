"""The engine host process, driven with the stub engine (no Blender, no GPU).

Run: python -m pytest tests/test_host.py -q
"""

import json
import os
import shutil
import sys
import threading
import time
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
import build_stub_engine  # noqa: E402

# The package's own __init__ imports bpy; bridge does not need it.
package = types.ModuleType("liquidizer")
package.__path__ = [os.path.join(ROOT, "liquidizer")]
sys.modules.setdefault("liquidizer", package)
from liquidizer import bridge  # noqa: E402

pytestmark = pytest.mark.skipif(build_stub_engine.compiler() is None, reason="no C compiler")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    # Loaded from a path no ASCII-only code survives; MinGW cannot write to one.
    built = build_stub_engine.build(str(tmp_path_factory.mktemp("stub")))
    return shutil.copy(built, tmp_path_factory.mktemp("engine č"))


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "setup ž.json"
    path.write_text(json.dumps({"scene": {"initial_interfaces": []}}), encoding="utf-8")
    return str(path)


def test_session(engine, setup, tmp_path):
    with bridge.Session(engine, setup) as session:
        assert session.host.info == {"api_version": 1, "version": "stub", "max_particles": 1_000_000,
                                     "first_start": False}
        assert bridge.first_start is None
        assert bridge.particle_limit == 1_000_000  # what the panel shows
        session.initialize()
        assert session.advance_to(0.05) == 10
        mesh = session.surface_mesh(velocities=True, normals=False)
        assert mesh.time == 0.05 and mesh.frame == 10
        assert mesh.positions.shape == mesh.velocities.shape == (8, 3) and mesh.normals.shape == (0, 3)
        assert mesh.indices.dtype == np.uint32 and len(mesh.indices) == 36
        assert np.allclose(mesh.positions[0], (-0.975, 0.0, -1.0))
        assert np.allclose(mesh.velocities, (0.5, 0.0, 0.0))

        state = session.save_state()
        session.advance_to(0.1)
        positions, velocities, ids = session.particle_motion()
        assert ids.tolist() == list(range(256)) and positions.shape == velocities.shape == (256, 3)
        session.restore_state(state)
        assert session.get_time() == (0.05, 0.005, 10)
        assert state.info()[0] == 0.05
        session.discard_state(state)

        checkpoint = str(tmp_path / "checkpoint š.bin")
        session.write_checkpoint(checkpoint)
        session.reset()
        assert session.get_time()[0] == 0.0
        session.load_checkpoint(checkpoint)
        assert session.get_time()[0] == 0.05
        process = session.host.process
    assert process.returncode == 0


def test_errors_keep_the_session(engine, setup):
    with bridge.Session(engine, setup) as session:
        session.initialize()
        session.advance_to(0.05)
        with pytest.raises(bridge.BridgeError) as error:
            session.advance_to(0.01)
        assert (error.value.status, error.value.code) == (1, "invalid_advance_time")
        assert session.get_time()[0] == 0.05


def test_validate(engine):
    good = bridge.Bridge(engine).validate_setup('{"initial_interfaces": []}', None)
    assert good.ok and good.engine_version == "stub"
    bad = bridge.Bridge(engine).validate_setup("{}", None)
    assert (bad.ok, bad.error_code) == (False, "invalid_setup")


def test_particle_limit_is_explained(engine, setup, monkeypatch):
    monkeypatch.setenv("STUB_ENGINE", "limit")
    with bridge.Session(engine, setup) as session, pytest.raises(bridge.BridgeError) as error:
        session.initialize()
    assert error.value.code == "particle_limit"
    assert "1,000,000 particles" in error.value.message and "lower the resolution" in error.value.message


def test_the_first_start_reports_its_progress(engine, setup, monkeypatch):
    monkeypatch.setenv("STUB_ENGINE", "first")
    assert bridge.Bridge(engine).validate_setup('{"initial_interfaces": []}', None).ok
    assert bridge.first_start is None  # validation compiles nothing
    shares = []
    with bridge.Session(engine, setup) as session:
        thread = threading.Thread(target=session.initialize)
        thread.start()
        while thread.is_alive():
            if (start := bridge.first_start) is not None:
                shares.append(start.share)
            time.sleep(0.02)
        assert bridge.first_start is None  # a preview may wait here for long
        assert shares == sorted(shares) and shares[0] < 0.1 and 0.95 < shares[-1] < 1.0, shares[::10]
        assert session.advance_to(0.05) == 10  # the pipe is in step again
        session.advance_to(0.1)
        assert session.host._first_start is None


def test_a_crash_is_an_error(engine, setup, monkeypatch):
    monkeypatch.setenv("STUB_ENGINE", "crash")
    session = bridge.Session(engine, setup)
    session.initialize()
    with pytest.raises(bridge.BridgeError) as error:
        session.advance_to(0.05)
    assert error.value.code == "engine_stopped" and "exit code 3" in error.value.message
    session.close()


def test_a_file_that_is_no_library(tmp_path, setup):
    path = tmp_path / build_stub_engine.NAME
    path.write_bytes(b"not a library")
    with pytest.raises(bridge.BridgeError) as error:
        bridge.Session(str(path), setup)
    assert error.value.code == "host_error"
