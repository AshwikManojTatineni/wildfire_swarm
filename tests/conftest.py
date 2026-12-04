"""Load the pure-Python modules (forest, fire, topdown, mission) straight from their files.

Importing the package normally registers Isaac Lab tasks, which needs Isaac Lab; these modules
only need numpy / trimesh / torch / pillow, so the tests load them directly.
"""
import importlib.util
import sys
from pathlib import Path

SWARM = Path(__file__).resolve().parents[1] / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"ncr_swarm_{name}", SWARM / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


forest = _load("forest")
fire = _load("fire")
topdown = _load("topdown")
mission = _load("mission")
