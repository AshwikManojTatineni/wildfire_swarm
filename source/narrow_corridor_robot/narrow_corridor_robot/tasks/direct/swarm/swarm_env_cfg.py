"""Configuration of the wildfire swarm task: 1 thermal UAV + 4 ground robots in a generated forest.

Runs headless with physics only (no RTX), so it works on A100/H100/H200 as well as L40S.
Sensors are Warp ray-casters against the forest terrain mesh: a 2D LiDAR on each ground robot and
a 5x5 downward thermal ray grid under the UAV.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from .forest import forest_tile

TILE = 40.0          # forest tile edge [m]; one environment lives on one tile
NUM_UGV = 4
UGV_NAMES = [f"ugv_{i}" for i in range(NUM_UGV)]
MAP_POOL = 8         # shared map is pooled to MAP_POOL x MAP_POOL for the observations
LIDAR_RAYS = 36      # 360 deg / 10 deg
THERMAL_RAYS = 25    # 5 x 5 grid


@configclass
class ForestTerrainCfg(SubTerrainBaseCfg):
    function = forest_tile
    tree_density_range: tuple[float, float] = (0.01, 0.04)   # trees per m^2
    trunk_radius_range: tuple[float, float] = (0.15, 0.4)
    trunk_height: float = 6.0
    clearing_radius: float = 6.0


def _ugv_cfg(i: int) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/UGV_{i}",
        spawn=sim_utils.CylinderCfg(
            radius=0.35,
            height=0.4,
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(linear_damping=0.0, angular_damping=0.5),
            mass_props=sim_utils.MassPropertiesCfg(mass=30.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.05, dynamic_friction=0.05, friction_combine_mode="min"
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0 * (i - 1.5), 0.0, 0.25)),
    )


def _lidar_cfg(i: int) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path=f"/World/envs/env_.*/UGV_{i}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=(0.0, 0.0), horizontal_fov_range=(-180.0, 180.0), horizontal_res=10.0
        ),
        max_distance=10.0,
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class SwarmEnvCfg(DirectMARLEnvCfg):
    # env: 240 Hz physics, 10 Hz decisions
    decimation = 24
    episode_length_s = 90.0
    possible_agents = ["uav", *UGV_NAMES]
    action_spaces = {"uav": 2, **{n: 2 for n in UGV_NAMES}}
    # uav: pos 3 + vel 3 + thermal 25 + map 64;  ugv: pos 2 + vel 2 + yaw (sin, cos) 2 + lidar 36 + map 64
    observation_spaces = {
        "uav": 6 + THERMAL_RAYS + MAP_POOL**2,
        **{n: 6 + LIDAR_RAYS + MAP_POOL**2 for n in UGV_NAMES},
    }
    state_space = -1  # centralised critic sees all observations concatenated

    sim: SimulationCfg = SimulationCfg(dt=1 / 240, render_interval=decimation)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=TILE, replicate_physics=True)

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(TILE, TILE),
            num_rows=8,
            num_cols=8,
            curriculum=False,
            sub_terrains={"forest": ForestTerrainCfg(proportion=1.0)},
        ),
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.35, 0.2)),
        debug_vis=False,
    )

    uav: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/UAV",
        spawn=sim_utils.SphereCfg(
            radius=0.3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.5),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.6, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 10.0)),
    )
    # one field per robot (plain fields keep Hydra overrides and YAML dumps working)
    ugv_0: RigidObjectCfg = _ugv_cfg(0)
    ugv_1: RigidObjectCfg = _ugv_cfg(1)
    ugv_2: RigidObjectCfg = _ugv_cfg(2)
    ugv_3: RigidObjectCfg = _ugv_cfg(3)

    thermal: RayCasterCfg = RayCasterCfg(
        prim_path="/World/envs/env_.*/UAV",
        ray_alignment="world",
        pattern_cfg=patterns.GridPatternCfg(resolution=3.0, size=(12.0, 12.0), direction=(0.0, 0.0, -1.0)),
        max_distance=30.0,
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
    )
    lidar_0: RayCasterCfg = _lidar_cfg(0)
    lidar_1: RayCasterCfg = _lidar_cfg(1)
    lidar_2: RayCasterCfg = _lidar_cfg(2)
    lidar_3: RayCasterCfg = _lidar_cfg(3)

    # control
    uav_altitude = 10.0          # [m]
    uav_max_speed = 4.0          # [m/s]
    ugv_max_speed = 2.0          # [m/s]
    ugv_max_yaw_rate = 1.5       # [rad/s]
    vel_gain = 8.0               # [1/s] force-based velocity tracking

    # fire (FireGrid parameters) and mission
    fire_cell = 1.0              # [m]
    fire_spread_prob = 0.05
    num_ignitions = 2
    ignition_min_radius = 9.0    # [m] from the tile centre (outside the clearing)
    suppress_radius = 3.0        # [m]
    suppress_rate = 0.5          # intensity per second while dwelling
    dwell_speed = 0.3            # [m/s] a ground robot suppresses only when nearly stopped
    collision_dist = 0.45        # [m] LiDAR range that counts as a collision

    # rewards (team reward shared by all agents)
    rew_suppress = 5.0
    rew_detect = 0.5
    rew_approach = -0.02         # per metre, mean UGV distance to nearest known hotspot
    rew_collision = -1.0
    rew_time = -0.01
    rew_fire_out = 20.0
    rew_out_of_bounds = -10.0

    # top-down video of env 0 (set by play.py)
    record_video: bool = False
    video_path: str = "topdown.mp4"
