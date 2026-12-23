"""Run the headless Blender tests, several at a time.

  python tests/run_blender_tests.py [--stub] [--jobs N] [--skip NAME ...] [NAME ...]

NAME is a test's file name without ``test_blender_`` and ``.py``; the default is
every test the engine at hand can run. Set $BLENDER if Blender is not on the
PATH, and $LIQUIDIZER_ENGINE to an engine library, or pass --stub to compile
and use ``stub_engine.c``: no GPU, and only the tests that do not look at the
liquid itself. zip_install runs when $LIQUIDIZER_ZIP names a packaged release.
"""

import argparse
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TIMEOUT_S = 600
# Tests that hold with the stub engine: everything but the physics.
STUB_TESTS = (
    "alembic", "animated_collider", "async", "bake", "bake_cancel", "integration", "live_preview",
    "motion_mapping", "outlet", "outlet_modes", "particle_preview", "quick_setup", "resume", "scene_checks")


def run(name: str, environment: dict) -> tuple[str, bool, float, str]:
    started = time.monotonic()
    command = [os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "--python-exit-code", "1",
               "--python", os.path.join(HERE, f"test_blender_{name}.py")]
    try:
        done = subprocess.run(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=TIMEOUT_S, encoding="utf-8", errors="replace")
        passed, output = done.returncode == 0, done.stdout
    except subprocess.TimeoutExpired as exc:
        passed, output = False, f"{(exc.stdout or b'').decode('utf-8', 'replace')}\ntimed out"
    return name, passed, time.monotonic() - started, output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--skip", nargs="+", default=[], metavar="NAME")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()

    environment = dict(os.environ)
    names = sorted(os.path.basename(p)[len("test_blender_"):-len(".py")]
                   for p in glob.glob(os.path.join(HERE, "test_blender_*.py")))
    if args.stub:
        import build_stub_engine
        environment["LIQUIDIZER_ENGINE"] = build_stub_engine.build(os.path.join(HERE, "..", "build"))
        names = [n for n in names if n in STUB_TESTS]
    elif not os.path.isfile(environment.get("LIQUIDIZER_ENGINE", "")):
        parser.error("set LIQUIDIZER_ENGINE to an engine library, or pass --stub")
    if not environment.get("LIQUIDIZER_ZIP") and "zip_install" in names:
        names.remove("zip_install")
        print("SKIP zip_install (LIQUIDIZER_ZIP is not set)")
    names = [n for n in args.names or names if n not in args.skip]
    failed = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, passed, seconds, output in pool.map(lambda n: run(n, environment), names):
            print(f"{'PASS' if passed else 'FAIL'} {name} ({seconds:.0f} s)", flush=True)
            if not passed:
                failed.append(name)
                print(output[-6000:], flush=True)
    print(f"{len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
