"""Compile the stub engine and print its path.

  python tests/build_stub_engine.py [OUTPUT_DIR]

Needs a C compiler: $CC, or cc, clang or gcc on the PATH.
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = {"win32": "liquidizer_engine.dll", "darwin": "libliquidizer_engine.dylib"}.get(
    sys.platform, "libliquidizer_engine.so")


def compiler() -> str | None:
    return next(filter(None, map(shutil.which, (os.environ.get("CC", ""), "cc", "clang", "gcc"))), None)


def build(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(os.path.abspath(out_dir), NAME)
    if compiler() is None:
        raise SystemExit("no C compiler found: put cc, clang or gcc on the PATH, or set $CC")
    flags = ["-D_CRT_SECURE_NO_WARNINGS"] if sys.platform == "win32" else ["-fPIC"]
    subprocess.run([compiler(), "-shared", "-O1", *flags, "-o", path, os.path.join(HERE, "stub_engine.c")],
                   check=True)
    return path


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build")))
