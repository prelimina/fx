"""Headless install test of a packaged release (GPU, Vulkan).

Installs $LIQUIDIZER_ZIP (made by ``tools/build_zip.py --engine``) with
Blender into an isolated user directory, loads the installed add-on, and
bakes from its own engine with LIQUIDIZER_ENGINE unset: the path a user who
installed the zip gets.

Run from the repo root:
  LIQUIDIZER_ZIP=dist/liquidizer-VERSION-PLATFORM.zip \\
  PRELIMINA_BACKEND=vulkan PRELIMINA_STRICT_BACKEND=1 \\
  blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_zip_install.py
"""

import importlib.util
import json
import os
import shutil
import sys
import subprocess
import tempfile

import bpy

CACHE_DIR = tempfile.mkdtemp(prefix="liquidizer-zipinstall-")


def load_installed(zip_path: str):
    user_dir = tempfile.mkdtemp(prefix="liquidizer-installed-")
    environment = dict(os.environ, BLENDER_USER_RESOURCES=user_dir)
    subprocess.run([bpy.app.binary_path, "-b", "--factory-startup",
                    "--command", "extension", "install-file",
                    "-r", "user_default", "-e", zip_path],
                   env=environment, check=True)
    package = os.path.join(user_dir, "extensions", "user_default", "liquidizer")
    spec = importlib.util.spec_from_file_location(
        "liquidizer_addon", os.path.join(package, "__init__.py"),
        submodule_search_locations=[package],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["liquidizer_addon"] = module
    spec.loader.exec_module(module)
    module.register()
    return module


def make_cube(name, location, size):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def loaded_libraries(pid: int) -> list[str]:
    """Paths of the libraries a process has loaded (Windows and Linux)."""
    if os.name != "nt":
        with open(f"/proc/{pid}/maps") as fh:
            return sorted({line.split(maxsplit=5)[5].strip() for line in fh if ".so" in line})
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.K32EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    kernel32.K32GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    process = kernel32.OpenProcess(0x0410, False, pid)  # query information, read memory
    assert process, ctypes.get_last_error()
    modules, needed = (wintypes.HMODULE * 1024)(), wintypes.DWORD()
    assert kernel32.K32EnumProcessModules(process, modules, ctypes.sizeof(modules), ctypes.byref(needed))
    paths, buffer = [], ctypes.create_unicode_buffer(32768)
    for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        kernel32.K32GetModuleFileNameExW(process, module, buffer, len(buffer))
        paths.append(buffer.value)
    kernel32.CloseHandle(process)
    return paths


def check_process_boundary(addon, setup_path: str) -> None:
    """The engine and every library packaged with it run in the host process,
    from the installed lib/ folder, and none of them in Blender."""
    library = addon.bridge.find_library("")
    lib_dir = os.path.dirname(library)
    packaged = {n for n in os.listdir(lib_dir) if n.endswith(".dll") or ".so" in n}
    with addon.bridge.Session(library, setup_path) as session:
        session.initialize()
        host = {os.path.basename(p): p for p in loaded_libraries(session.host.process.pid)}
        blender = {os.path.basename(p) for p in loaded_libraries(os.getpid())}
    assert packaged and packaged <= set(host), f"not loaded: {packaged - set(host)}"
    for name in packaged:
        assert os.path.samefile(os.path.dirname(host[name]), lib_dir), f"from outside the package: {host[name]}"
    # OpenMP's runtime is a common library that Blender may ship too.
    shared = {n for n in packaged & blender if "omp" not in n}
    assert not shared, f"loaded in Blender: {shared}"


def main():
    os.environ.pop("LIQUIDIZER_ENGINE", None)  # force package-relative lib/ lookup
    zip_path = os.path.abspath(os.environ["LIQUIDIZER_ZIP"])
    subprocess.run([bpy.app.binary_path, "-b", "--factory-startup",
                    "--command", "extension", "validate", zip_path], check=True)
    addon = load_installed(zip_path)
    assert hasattr(bpy.types, "LIQUIDIZER_PT_simulation"), "panel not registered"
    assert os.path.isfile(addon.bridge.find_library("")), \
        "the packaged engine was not found"

    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.liquidizer.resolution_cells = 32
    scene.liquidizer.cache_dir = CACHE_DIR
    scene.frame_start, scene.frame_end = 1, 3
    scene.render.fps = 24

    fluid = make_cube("water", (0.0, 0.0, 1.0), size=2.0)
    fluid.liquidizer.role = "FLUID"
    tank = make_cube("tank", (0.0, 0.0, 1.0), size=4.0)
    tank.liquidizer.role = "COLLIDER"
    tank.liquidizer.invert = True

    # Native code (Slang) reports a missing downstream compiler on fd 2 and
    # carries on with unoptimized SPIR-V; capture it so the test can fail.
    captured = tempfile.TemporaryFile(mode="w+b")
    sys.stderr.flush()
    saved_fd = os.dup(2)
    os.dup2(captured.fileno(), 2)
    try:
        rc = bpy.ops.liquidizer.bake_cache()
    finally:
        sys.stderr.flush()
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
    captured.seek(0)
    native_log = captured.read().decode("utf-8", "replace")
    sys.stderr.write(native_log)
    assert rc == {"FINISHED"}, scene.liquidizer.last_status
    assert "failed to load downstream compiler" not in native_log, \
        "bundled Slang cannot find its downstream compilers (spirv-opt)"
    meta = json.load(open(os.path.join(CACHE_DIR, "cache", "meta.json")))
    assert [f["frame"] for f in meta["frames"]] == [1, 2, 3], meta["frames"]

    if sys.platform != "darwin":
        check_process_boundary(addon, scene.liquidizer.setup_path)
    print("ZIP_INSTALL_PASS")


main()
