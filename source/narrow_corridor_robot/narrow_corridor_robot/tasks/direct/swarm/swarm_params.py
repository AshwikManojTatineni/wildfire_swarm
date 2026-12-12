from __future__ import annotations

from types import SimpleNamespace

TILE = 20.0
NUM_UAV = 3
NUM_UGV = 4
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
UAV_OBS = 6 + THERMAL_RAYS + 2 * MAP_POOL**2 + SECTIONS**2 + 2 * (NUM_UAV - 1) + SENSE + AGE_OBS
UGV_OBS = 6 + LIDAR_RAYS + 2 * MAP_POOL**2 + SECTIONS**2 + 2 * (NUM_UGV - 1) + SENSE + GOAL_OBS


class ForestParams:
    grid_spacing = 0.5
    octaves = 6
    persistence = 0.3
    lacunarity = 2.0
    roughness_range = (0.75, 1.5)
    clearing_radius = 3.5
    clearing_offset = START_XY
    clearing_blend = 6.0
    tree_density_range = (22.0, 30.0)
    tree_height_range = (4.0, 7.5)
    species_mix = {"birch": 40.0, "spruce": 35.0, "pine": 25.0}
    tree_gap = 1.0
    rock_density_range = (1.0, 3.0)
    rock_radius_range = (0.15, 0.4)


def forest_cfg():
    values = {k: v for k, v in vars(ForestParams).items() if not k.startswith("_")}
    return SimpleNamespace(size=(TILE, TILE), **values)


class SwarmParams:
    physics_dt = 1 / 240
    decimation = 24
    episode_length_s = 60.0

    thermal_resolution = 0.75
    thermal_size = 12.0
    thermal_range = 30.0
    lidar_range = 10.0
    lidar_heights = (0.3, 0.5)
    lidar_wall_tol = 0.25

    uav_altitude = 10.0
    uav_altitude_step = 1.0
    uav_max_speed = 2.0
    ugv_max_speed = 1.0
    ugv_max_yaw_rate = 1.5
    ugv_radius = 0.45
    wheel_radius = 0.14
    wheel_base = 0.4132
    vel_gain = 8.0
    att_kp = 64.0
    att_kd = 16.0

    thermal_ground_z = 2.2

    fire_cell = 1.0
    fire_spread_prob = 0.025
    fire_model = "ca"
    fire_ca_period = 34.0
    fire_spot_rate = 0.002
    fire_spot_dist = 1.5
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
    collision_dist = 0.5
    ugv_pair_dist = 1.0

    occ_cell = 0.25
    lidar_every = 2
    lidar_hit_w = 3.0
    lidar_free_w = -1.0
    thermal_top_w = 2.0
    thermal_ground_w = -1.0
    canopy_crown = 1.4
    canopy_closed = 0.55
    trail_period = 1.0
    trail_ttl = 3.0
    stuck_move = 0.3
    stuck_hold = 3.0
    stuck_ahead = 0.6
    stuck_radius = 0.3
    help_ttl = 4.0
    assist_radius = 3.0
    assist_gain = 0.05
    comm_range_air = 60.0
    comm_range_air_ground = 30.0
    comm_range_ground = 10.0
    goal_ttl = 10.0
    ugv_gps = False
    gps_sigma = 1.5
    gps_period = 1.0
    gps_gain = 0.15
    uav_gps_sigma = 0.5
    uav_gps_period = 0.2
    uav_gps_gain = 0.5
    odom_noise = 0.05
    match_gain = 0.5
    comm_loss = 0.05
    wind_speed_range = (1.0, 4.0)
    smoke_tau = 15.0

    rew_suppress = 5.0
    rew_detect = 0.5
    rew_approach = 0.5
    rew_collision = -1.0
    rew_contact = -0.05
    rew_cover = 1.0
    rew_burn = -0.05
    rew_time = -0.01
    rew_fire_out = 20.0
    rew_reach = 10.0
    rew_smoke = 0.5
    rew_monitor = 20.0
    rew_goal = 2.0
    rew_out_of_bounds = -20.0


def params_dict() -> dict:
    out = {k: v for k, v in globals().items() if k.isupper()}
    out.update({k: v for k, v in vars(SwarmParams).items() if not k.startswith("_")})
    return out
