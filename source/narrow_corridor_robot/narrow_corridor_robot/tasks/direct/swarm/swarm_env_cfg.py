from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectMARLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets.robots.quadcopter import CRAZYFLIE_CFG

from .forest import forest_tile

TILE = 20.0
NUM_UAV = 3
NUM_UGV = 6
UAV_NAMES = [f"uav_{i}" for i in range(NUM_UAV)]
UGV_NAMES = [f"ugv_{i}" for i in range(NUM_UGV)]
MAP_POOL = 8
SECTIONS = 4
START_XY = (-5.0, 0.0)
LIDAR_RAYS = 36
LIDAR_SCAN = 180
THERMAL_RAYS = 25
SENSE = 6
GOAL_OBS = 4
AGE_OBS = MAP_POOL**2
ROBOTS = os.environ.get("NCR_ASSET_ROOT", ISAAC_NUCLEUS_DIR) + "/Robots"


@configclass
class ForestTerrainCfg(SubTerrainBaseCfg):
    function = forest_tile
    grid_spacing: float = 0.5
    octaves: int = 6
    persistence: float = 0.3
    lacunarity: float = 2.0
    roughness_range: tuple[float, float] = (0.75, 1.5)
    clearing_radius: float = 3.5
    clearing_offset: tuple[float, float] = START_XY
    clearing_blend: float = 6.0
    tree_density_range: tuple[float, float] = (15.0, 25.0)
    tree_height_range: tuple[float, float] = (4.0, 7.5)
    species_mix: dict = {"birch": 40.0, "spruce": 35.0, "pine": 25.0}
    tree_gap: float = 0.6
    rock_density_range: tuple[float, float] = (1.0, 3.0)
    rock_radius_range: tuple[float, float] = (0.15, 0.4)


JETBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ROBOTS}/NVIDIA/Jetbot/jetbot.usd",
        activate_contact_sensors=False,
    ),
    actuators={"wheels": ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint"], stiffness=0.0, damping=None)},
)


def _ugv_cfg(i: int) -> ArticulationCfg:
    return JETBOT_CFG.replace(
        prim_path=f"/World/envs/env_.*/UGV_{i}",
        init_state=ArticulationCfg.InitialStateCfg(pos=(START_XY[0], START_XY[1] + 0.5 * (i - 2.5), 0.05)),
    )


def _uav_cfg(i: int) -> ArticulationCfg:
    return CRAZYFLIE_CFG.replace(
        prim_path=f"/World/envs/env_.*/UAV_{i}",
        spawn=CRAZYFLIE_CFG.spawn.replace(usd_path=f"{ROBOTS}/Bitcraze/Crazyflie/cf2x.usd"),
        init_state=CRAZYFLIE_CFG.init_state.replace(pos=(START_XY[0], START_XY[1] + 1.5 * (i - 1), 10.0 + i)),
    )


def _thermal_cfg(i: int) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path=f"/World/envs/env_.*/UAV_{i}",
        ray_alignment="world",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.75, size=(12.0, 12.0), direction=(0.0, 0.0, -1.0)),
        max_distance=30.0,
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
    )


def _lidar_cfg(i: int, z: float = 0.1) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path=f"/World/envs/env_.*/UGV_{i}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, z)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=(0.0, 0.0), horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=360.0 / LIDAR_SCAN
        ),
        max_distance=10.0,
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class SwarmEnvCfg(DirectMARLEnvCfg):
    decimation = 24
    episode_length_s = 60.0
    possible_agents = [*UAV_NAMES, *UGV_NAMES]
    action_spaces = {n: 2 for n in possible_agents}
    observation_spaces = {
        **{n: 6 + THERMAL_RAYS + 2 * MAP_POOL**2 + SECTIONS**2 + 2 * (NUM_UAV - 1) + SENSE + AGE_OBS
            for n in UAV_NAMES},
        **{n: 6 + LIDAR_RAYS + 2 * MAP_POOL**2 + SECTIONS**2 + 2 * (NUM_UGV - 1) + SENSE + GOAL_OBS
            for n in UGV_NAMES},
    }
    state_space = -1

    sim: SimulationCfg = SimulationCfg(dt=1 / 240, render_interval=decimation)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=TILE, replicate_physics=True)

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

    uav_0: ArticulationCfg = _uav_cfg(0)
    uav_1: ArticulationCfg = _uav_cfg(1)
    uav_2: ArticulationCfg = _uav_cfg(2)
    ugv_0: ArticulationCfg = _ugv_cfg(0)
    ugv_1: ArticulationCfg = _ugv_cfg(1)
    ugv_2: ArticulationCfg = _ugv_cfg(2)
    ugv_3: ArticulationCfg = _ugv_cfg(3)
    ugv_4: ArticulationCfg = _ugv_cfg(4)
    ugv_5: ArticulationCfg = _ugv_cfg(5)

    thermal_0: RayCasterCfg = _thermal_cfg(0)
    thermal_1: RayCasterCfg = _thermal_cfg(1)
    thermal_2: RayCasterCfg = _thermal_cfg(2)
    lidar_0: RayCasterCfg = _lidar_cfg(0)
    lidar_1: RayCasterCfg = _lidar_cfg(1)
    lidar_2: RayCasterCfg = _lidar_cfg(2)
    lidar_3: RayCasterCfg = _lidar_cfg(3)
    lidar_4: RayCasterCfg = _lidar_cfg(4)
    lidar_5: RayCasterCfg = _lidar_cfg(5)
    lidar_hi_0: RayCasterCfg = _lidar_cfg(0, 0.3)
    lidar_hi_1: RayCasterCfg = _lidar_cfg(1, 0.3)
    lidar_hi_2: RayCasterCfg = _lidar_cfg(2, 0.3)
    lidar_hi_3: RayCasterCfg = _lidar_cfg(3, 0.3)
    lidar_hi_4: RayCasterCfg = _lidar_cfg(4, 0.3)
    lidar_hi_5: RayCasterCfg = _lidar_cfg(5, 0.3)
    lidar_wall_tol = 0.25

    uav_altitude = 10.0
    uav_altitude_step = 1.0
    uav_max_speed = 2.0
    ugv_max_speed = 1.0
    ugv_max_yaw_rate = 2.0
    wheel_radius = 0.0336
    wheel_base = 0.1125
    vel_gain = 8.0
    att_kp = 64.0
    att_kd = 16.0

    thermal_ground_z = 2.2

    fire_cell = 1.0
    fire_spread_prob = 0.025
    num_ignitions = 3
    ignition_min_radius = 5.0
    ignition_edge = 2.0
    new_zone_prob = 0.02
    max_zones = NUM_UGV
    reach_radius = 4.0
    priority_radius = 5.0
    suppress_radius = 3.0
    suppress_rate = 0.5
    dwell_speed = 0.15
    collision_dist = 0.2
    ugv_pair_dist = 0.3

    occ_cell = 0.5
    occ_min_hits = 3
    occ_decay = 0.9
    comm_range_air = 60.0
    comm_range_air_ground = 30.0
    comm_range_ground = 10.0
    goal_ttl = 10.0
    gps_sigma = 1.5
    gps_period = 1.0
    gps_gain = 0.15
    odom_noise = 0.05
    match_gain = 0.5
    comm_loss = 0.05
    wind_speed_range = (0.5, 2.0)
    smoke_tau = 15.0

    rew_suppress = 5.0
    rew_detect = 0.5
    rew_approach = 0.5
    rew_collision = -2.0
    rew_cover = 1.0
    rew_burn = -0.05
    rew_time = -0.01
    rew_fire_out = 20.0
    rew_reach = 10.0
    rew_smoke = 0.5
    rew_monitor = 20.0
    rew_goal = 2.0
    rew_out_of_bounds = -100.0

    show_fire: bool = False
    fire_markers: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Fire",
        markers={
            "fire": sim_utils.CuboidCfg(
                size=(1.0, 1.0, 0.1),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.25, 0.0), emissive_color=(1.0, 0.3, 0.0)
                ),
            )
        },
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=(-2.5, -2.5, 1.8), lookat=(0.0, 0.0, 0.0), origin_type="asset_root", asset_name="ugv_0", env_index=0
    )
