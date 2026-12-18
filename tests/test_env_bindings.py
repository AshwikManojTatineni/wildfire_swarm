import ast
from pathlib import Path

SWARM = Path(__file__).resolve().parents[1] / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"
HOOKS = {"_get_observations", "_get_rewards", "_get_dones", "_get_states", "_pre_physics_step", "_apply_action",
         "_reset_idx", "_setup_scene"}


def names(path, cls):
    tree = ast.parse((SWARM / path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    out = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
    out |= {t.id for n in node.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    return out


def test_isaac_lab_env_binds_every_core_hook_that_directmarlenv_would_shadow():
    core = names("swarm_core.py", "SwarmCore") & HOOKS
    assert core, "the core should provide some DirectMARLEnv hooks"
    assert core <= names("swarm_env.py", "SwarmEnv")
