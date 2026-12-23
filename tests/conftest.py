"""test_blender_*.py are headless-Blender scripts (they call main() on
import and need bpy); they are not pytest tests. Run them with
``blender -b --factory-startup --python-exit-code 1 --python <file>`` instead."""

import glob
import os

collect_ignore = [
    os.path.basename(p)
    for p in glob.glob(os.path.join(os.path.dirname(__file__), "test_blender_*.py"))
]
