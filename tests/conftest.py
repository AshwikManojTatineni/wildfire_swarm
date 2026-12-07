import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWARM = ROOT / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"
RENDER = ROOT / "scripts/render"
sys.path.insert(0, str(RENDER))


def _load(name: str, folder: Path = SWARM):
    spec = importlib.util.spec_from_file_location(f"ncr_swarm_{name}", folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


forest = _load("forest")
fire = _load("fire")
mission = _load("mission")
consensus = _load("consensus")
scene = _load("scene", RENDER)
fire_service = _load("fire_service", ROOT / "scripts")
