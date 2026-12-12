from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectMARLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets.robots.quadcopter import CRAZYFLIE_CFG

from .forest import forest_tile
from .swarm_params import (LIDAR_SCAN, NUM_UAV, NUM_UGV, START_XY, TILE, UAV_NAMES, UAV_OBS, UGV_NAMES, UGV_OBS,
                           ForestParams, SwarmParams)

__all__ = ["NUM_UAV", "NUM_UGV", "TILE", "SwarmEnvCfg", "ForestTerrainCfg"]

ROBOTS = os.environ.get("NCR_ASSET_ROOT", ISAAC_NUCLEUS_DIR) + "/Robots"


@configclass
class ForestTerrainCfg(SubTerrainBaseCfg, ForestParams):
    function = forest_tile


CARTER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ROBOTS}/NVIDIA/NovaCarter/nova_carter.usd",
        activate_contact_sensors=False,
    ),
    actuators={
        "wheels": ImplicitActuatorCfg(joint_names_expr=["joint_wheel_.*"], stiffness=0.0, damping=None),
        "casters": ImplicitActuatorCfg(joint_names_expr=["joint_caster_.*", "joint_swing_.*"], stiffness=None,
                                       damping=None),
    },
)


def _ugv_cfg(i: int) -> ArticulationCfg:
    return CARTER_CFG.replace(
        prim_path=f"/World/envs/env_.*/UGV_{i}",
        init_state=ArticulationCfg.InitialStateCfg(pos=(START_XY[0], START_XY[1] + 1.2 * (i - 1.5), 0.05)),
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
        pattern_cfg=patterns.GridPatternCfg(resolution=SwarmParams.thermal_resolution,
                                            size=(SwarmParams.thermal_size, SwarmParams.thermal_size),
                                            direction=(0.0, 0.0, -1.0)),
        max_distance=SwarmParams.thermal_range,
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
    )


def _lidar_cfg(i: int, z: float = SwarmParams.lidar_heights[0]) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path=f"/World/envs/env_.*/UGV_{i}/chassis_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, z)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=(0.0, 0.0), horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=360.0 / LIDAR_SCAN
        ),
        max_distance=SwarmParams.lidar_range,
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class SwarmEnvCfg(DirectMARLEnvCfg, SwarmParams):
    decimation = SwarmParams.decimation
    trail_period = 0.0
    episode_length_s = SwarmParams.episode_length_s
    possible_agents = [*UAV_NAMES, *UGV_NAMES]
    action_spaces = {n: 2 for n in possible_agents}
    observation_spaces = {**{n: UAV_OBS for n in UAV_NAMES}, **{n: UGV_OBS for n in UGV_NAMES}}
    state_space = -1

    sim: SimulationCfg = SimulationCfg(dt=SwarmParams.physics_dt, render_interval=decimation,
                                       physx=PhysxCfg(gpu_max_rigid_patch_count=2**20))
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

    thermal_0: RayCasterCfg = _thermal_cfg(0)
    thermal_1: RayCasterCfg = _thermal_cfg(1)
    thermal_2: RayCasterCfg = _thermal_cfg(2)
    lidar_0: RayCasterCfg = _lidar_cfg(0)
    lidar_1: RayCasterCfg = _lidar_cfg(1)
    lidar_2: RayCasterCfg = _lidar_cfg(2)
    lidar_3: RayCasterCfg = _lidar_cfg(3)
    lidar_hi_0: RayCasterCfg = _lidar_cfg(0, SwarmParams.lidar_heights[1])
    lidar_hi_1: RayCasterCfg = _lidar_cfg(1, SwarmParams.lidar_heights[1])
    lidar_hi_2: RayCasterCfg = _lidar_cfg(2, SwarmParams.lidar_heights[1])
    lidar_hi_3: RayCasterCfg = _lidar_cfg(3, SwarmParams.lidar_heights[1])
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
        eye=(-4.0, -4.0, 2.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_root", asset_name="ugv_0", env_index=0
    )
