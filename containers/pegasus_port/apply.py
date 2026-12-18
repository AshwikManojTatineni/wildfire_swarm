import re
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "pegasus" / "simulator"


def patch(rel, pairs, regex=()):
    path = root / rel
    text = path.read_text()
    for old, new in pairs:
        if old not in text:
            raise SystemExit(f"{rel}: missing {old!r}")
        text = text.replace(old, new)
    for pattern, new in regex:
        text, n = re.subn(pattern, new, text)
        if n == 0:
            raise SystemExit(f"{rel}: no match {pattern!r}")
    path.write_text(text)


patch("logic/interface/pegasus_interface.py", [
    ("from isaacsim.core.api.world import World", "from pegasus.simulator.logic.interface.world import World"),
    ("from isaacsim.core.utils.stage import clear_stage, create_new_stage_async, update_stage_async, create_new_stage",
     "from isaacsim.core.experimental.utils.stage import create_new_stage, create_new_stage_async"),
    ("from isaacsim.core.utils.viewports import set_camera_view", "from isaacsim.core.rendering_manager import ViewportManager"),
    ("        clear_stage()", "        create_new_stage()"),
    ("isaacsim.core.api.world World instance", "World instance"),
    ("isaacsim.core.api.world: The world instance", "World: The world instance"),
    ("set_camera_view(eye=camera_position, target=camera_target)",
     'ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=camera_position, target=camera_target)'),
])

patch("logic/vehicles/multirotor.py", [
    ("from omni.isaac.dynamic_control import _dynamic_control\n", ""),
    ("        self._drag = config.drag\n",
     "        self._drag = config.drag\n        for i in range(self._thrusters._num_rotors):\n            self._part(\"/rotor\" + str(i))\n"),
    ("articulation = self.get_dc_interface().get_articulation(self._stage_prefix)", "articulation = None"),
    ('joint = self.get_dc_interface().find_articulation_dof(articulation, "joint" + str(rotor_number))',
     'joint = "joint" + str(rotor_number)'),
    ('rb = self.get_dc_interface().get_rigid_body(self._stage_prefix + "/body")\n', ""),
    ('rotors = [self.get_dc_interface().get_rigid_body(self._stage_prefix + "/rotor" + str(i)) for i in range(self._thrusters._num_rotors)]\n', ""),
    ("relative_poses = self.get_dc_interface().get_relative_body_poses(rb, rotors)",
     'relative_poses = self.relative_positions(["/rotor" + str(i) for i in range(self._thrusters._num_rotors)])'),
    ("relative_poses[i].p[1]", "relative_poses[i][1]"),
    ("-relative_poses[i].p[0]", "-relative_poses[i][0]"),
], regex=[(r"self\.get_dc_interface\(\)\.set_dof_velocity\(", "self.set_joint_velocity(")])

patch("logic/backends/ros2_backend.py", [
    ("from isaacsim.core.utils.extensions import enable_extension",
     "from isaacsim.core.experimental.utils.app import enable_extension"),
])

for rel in ("logic/interface/pegasus_interface.py", "logic/vehicles/multirotor.py", "logic/vehicles/vehicle.py",
            "logic/interface/world.py", "logic/backends/ros2_backend.py", "__init__.py"):
    text = (root / rel).read_text()
    for banned in ("isaacsim.core.api", "isaacsim.core.utils", "omni.isaac.", "dynamic_control", "get_dc_interface"):
        if banned in text:
            raise SystemExit(f"{rel}: still uses {banned}")
print("pegasus port applied")
