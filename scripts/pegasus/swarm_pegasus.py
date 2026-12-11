import argparse
import importlib
import json
import math
import os
import sys
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWARM = ROOT / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"

parser = argparse.ArgumentParser(description="Wildfire swarm on Isaac Sim 6.2: Pegasus Iris UAVs and Nova Carter AMRs.")
parser.add_argument("--method", default="dijkstra", help="Classical planner name, 'policy' or 'random'.")
parser.add_argument("--checkpoint", default=None, help="skrl MAPPO checkpoint for --method policy.")
parser.add_argument("--steps", type=int, default=600, help="Mission steps (10 per simulated second).")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="logs/pegasus", help="Results directory.")
parser.add_argument("--asset_root", default=os.environ.get("NCR_ASSET_ROOT", ""), help="Folder holding Robots/.")
parser.add_argument("--thermal", choices=["camera", "rays"], default="rays",
                    help="rays: thermal rays that pass the foliage like the Isaac Lab sensor; camera: RTX depth camera.")
parser.add_argument("--thermal_res", type=int, default=128, help="Thermal camera resolution (square).")
parser.add_argument("--lariad_root", default=os.environ.get("NCR_LARIAD_ROOT", ""), help="LARIAD terrain.generator/data.")
parser.add_argument("--canopy_spread", type=float, default=1.6, help="Crown width scale; closes the canopy over the AMRs.")
parser.add_argument("--video", action="store_true", help="Write a chase-camera RGB + thermal video.")
parser.add_argument("--video_res", type=int, nargs=2, default=[1280, 720])
parser.add_argument("--frame_every", type=int, default=1, help="Mission steps between replay frames.")
parser.add_argument("--no_map", action="store_true", help="Skip the live team-map video drawn from the replay.")
parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim window.")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": not args.gui, "renderer": "RaytracedLighting",
                     "width": args.video_res[0], "height": args.video_res[1]})

import numpy as np
import torch

try:
    import warp as wp
except ImportError:
    import isaacsim.core.experimental.utils.app as app_utils

    app_utils.enable_extension("omni.warp.core")
    import warp as wp
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation, XformPrim
from pegasus.simulator.logic.backends.backend import Backend, BackendConfig
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.params import ROBOTS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forest_scene
from scene import fire_zones


def swarm_modules():
    name = "ncr_swarm"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(SWARM)]
        sys.modules[name] = pkg
    return {m: importlib.import_module(f"{name}.{m}") for m in ("swarm_core", "swarm_params", "classical", "forest",
                                                                         "mission")}


M = swarm_modules()
core, P, classical, mission = M["swarm_core"], M["swarm_params"], M["classical"], M["mission"]
NUM_UAV, NUM_UGV, TILE = P.NUM_UAV, P.NUM_UGV, P.TILE
THERMAL_SIDE = int(round(math.sqrt(len(core.thermal_pattern(types.SimpleNamespace(**P.params_dict()), "cpu")[0]))))
wp.init()


@wp.kernel
def _raycast(mesh: wp.uint64, starts: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), max_t: float,
             miss: float, hits: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, starts[i], dirs[i], max_t)
    if q.result:
        hits[i] = starts[i] + q.t * dirs[i]
    else:
        hits[i] = wp.vec3(miss, miss, miss)


class RayCaster:
    def __init__(self, verts: np.ndarray, faces: np.ndarray, device: str):
        self.device = device
        self.mesh = wp.Mesh(points=wp.array(verts, dtype=wp.vec3, device=device),
                            indices=wp.array(faces.flatten().astype(np.int32), dtype=wp.int32, device=device))

    def cast(self, starts: torch.Tensor, dirs: torch.Tensor, max_t: float) -> torch.Tensor:
        shape = starts.shape
        s = wp.from_torch(starts.reshape(-1, 3).contiguous().float(), dtype=wp.vec3)
        d = wp.from_torch(dirs.expand_as(starts).reshape(-1, 3).contiguous().float(), dtype=wp.vec3)
        out = wp.empty(s.shape[0], dtype=wp.vec3, device=self.device)
        wp.launch(_raycast, dim=s.shape[0], inputs=[self.mesh.id, s, d, float(max_t), float("inf"), out], device=self.device)
        return wp.to_torch(out).view(shape)


class VelocityBackend(Backend):
    def __init__(self, cfg, mass=1.5, kr=3.5, kw=0.5, max_tilt=0.6):
        super().__init__(BackendConfig())
        self.cfg, self.m, self.g = cfg, mass, 9.81
        self.kr, self.kw, self.max_tilt = kr, kw, max_tilt
        self.v_xy = np.zeros(2)
        self.alt = 10.0
        self.state = None
        self.input_ref = [0.0, 0.0, 0.0, 0.0]

    def update_state(self, state):
        self.state = state

    def update_sensor(self, sensor_type, data):
        pass

    def update_graphical_sensor(self, sensor_type, data):
        pass

    def input_reference(self):
        return self.input_ref

    def start(self):
        pass

    def stop(self):
        pass

    def reset(self):
        self.v_xy[:] = 0.0

    def update(self, dt):
        s = self.state
        if s is None or self.vehicle is None:
            return
        v_des = np.array([self.v_xy[0], self.v_xy[1], 1.0 * (self.alt - s.position[2])])
        f = self.m * self.cfg.vel_gain * (v_des - s.linear_velocity) + np.array([0.0, 0.0, self.m * self.g])
        f[2] = max(f[2], 0.2 * self.m * self.g)
        horiz = np.linalg.norm(f[:2])
        limit = f[2] * np.tan(self.max_tilt)
        if horiz > limit:
            f[:2] *= limit / horiz
        R = Rotation.from_quat(s.attitude).as_matrix()
        thrust = float(f @ R[:, 2])
        z_des = f / np.linalg.norm(f)
        y_des = np.cross(z_des, np.array([1.0, 0.0, 0.0]))
        y_des /= np.linalg.norm(y_des)
        R_des = np.c_[np.cross(y_des, z_des), y_des, z_des]
        E = R_des.T @ R - R.T @ R_des
        e_r = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        tau = -self.kr * e_r - self.kw * np.asarray(s.angular_velocity)
        self.input_ref = self.vehicle.force_and_torques_to_velocities(thrust, tau)


def forest_world(seed: int):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    meshes, _ = M["forest"].forest_tile(rng.uniform(0.0, 1.0), P.forest_cfg())
    shift = np.array([TILE / 2, TILE / 2, 0.0], np.float32)
    parts = [(np.asarray(m.vertices, np.float32) - shift, np.asarray(m.faces, np.int64)) for m in meshes]
    return parts


def trunk_table(parts, device):
    rows = []
    for v, _ in parts[1:]:
        lo, hi = v.min(0), v.max(0)
        if hi[2] - lo[2] > 2.0:
            rows.append(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (hi[0] - lo[0]) / 2))
    return torch.tensor(rows or [(1e3, 1e3, 0.0)], dtype=torch.float32, device=device)[None]


def merge(parts):
    verts, faces, offset = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.concatenate(verts), np.concatenate(faces)


def preview_material(stage, path, color, roughness=0.8, emissive_from_primvar=False):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if emissive_from_primvar:
        color_reader = UsdShade.Shader.Define(stage, f"{path}/Color")
        color_reader.CreateIdAttr("UsdPrimvarReader_float3")
        color_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        out = color_reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
        alpha_reader = UsdShade.Shader.Define(stage, f"{path}/Alpha")
        alpha_reader.CreateIdAttr("UsdPrimvarReader_float")
        alpha_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayOpacity")
        alpha = alpha_reader.CreateOutput("result", Sdf.ValueTypeNames.Float)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(alpha)
        shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.05)
    else:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def add_mesh(stage, path, verts, faces, material=None, collide=True):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten().astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    prim = mesh.GetPrim()
    if collide:
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    return mesh


def build_scene(stage, parts, start_xy):
    for path, (v, f) in (("/World/Physics/terrain", parts[0]), ("/World/Physics/trees", merge(parts[1:]))):
        mesh = add_mesh(stage, path, v, f)
        UsdGeom.Imageable(mesh.GetPrim()).MakeInvisible()
    phys = UsdShade.Material.Define(stage, "/World/Looks/ground_physics")
    api = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
    api.CreateStaticFrictionAttr(1.0)
    api.CreateDynamicFrictionAttr(1.0)
    PhysxSchema.PhysxMaterialAPI.Apply(phys.GetPrim())
    for p in ("/World/Physics/terrain", "/World/Physics/trees"):
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(p)).Bind(phys, UsdShade.Tokens.weakerThanDescendants,
                                                                       "physics")
    verts, faces = merge(parts)
    return forest_scene.build_forest(stage, verts, faces, args.lariad_root, TILE / 2, start_xy, args.canopy_spread)


class FireOverlay:
    def __init__(self, stage, fire, elev):
        n, c = fire.n, fire.cell_m
        centers = fire.centers.cpu().numpy().reshape(-1, 2)
        z = elev.cpu().numpy().reshape(-1) + 0.04
        h = c / 2
        corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], np.float32)
        verts = np.concatenate([np.c_[centers + o, z] for o in corners])
        k = np.arange(n * n)
        quads = np.stack([k, k + n * n, k + 2 * n * n, k + 3 * n * n], 1)
        faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        mat = preview_material(stage, "/World/Looks/fire", (1.0, 0.4, 0.0), 0.6, emissive_from_primvar=True)
        self.mesh = add_mesh(stage, "/World/Visuals/fire", verts, faces, material=mat, collide=False)
        self.color = self.mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
        self.alpha = self.mesh.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.uniform)
        self.fire = fire

    def update(self):
        f = self.fire
        heat = f.intensity[0].flatten().cpu().numpy()
        burnt = (f.ever[0] & ~f.burning()[0]).flatten().cpu().numpy()
        color = np.zeros((len(heat), 3), np.float32)
        alpha = np.zeros(len(heat), np.float32)
        lit = heat > f.extinguish_below
        color[lit] = np.c_[4.0 + 8.0 * heat[lit], 1.0 + 3.0 * heat[lit], 0.1 * heat[lit]]
        alpha[lit] = 1.0
        color[burnt] = (0.03, 0.025, 0.02)
        alpha[burnt] = 1.0
        color, alpha = np.concatenate([color, color]), np.concatenate([alpha, alpha])
        self.color.Set(Vt.Vec3fArray.FromNumpy(color))
        self.alpha.Set(Vt.FloatArray.FromNumpy(alpha))


def look_at_quat_wxyz(eye, target):
    fwd = np.asarray(target, float) - np.asarray(eye, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    q = Rotation.from_matrix(np.c_[right, up, -fwd]).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


class ThermalCamera:
    def __init__(self, stage, body_path, res, fov_deg=62.0, offset_z=-0.12):
        self.path = f"{body_path}/thermal_cam"
        cam = UsdGeom.Camera.Define(stage, self.path)
        aperture = 20.955
        self.focal = aperture / (2.0 * math.tan(math.radians(fov_deg) / 2))
        cam.CreateFocalLengthAttr(self.focal)
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(aperture)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
        UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, offset_z))
        self.offset_z = offset_z
        self.res = res
        self.rp = rep.create.render_product(self.path, (res, res))
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.depth.attach([self.rp])
        f = self.focal / aperture * res
        u = np.arange(res) + 0.5
        self.ray_x = (u - res / 2) / f
        self.ray_y = -(u - res / 2) / f

    def points(self, pos, quat_xyzw, rows=None, cols=None):
        d = self.depth.get_data()
        if d is None or np.size(d) == 0:
            return None
        d = np.asarray(d, np.float32).reshape(self.res, self.res)
        rows = np.arange(self.res) if rows is None else rows
        cols = np.arange(self.res) if cols is None else cols
        dd = d[np.ix_(rows, cols)]
        x = self.ray_x[cols][None, :] * dd
        y = self.ray_y[rows][:, None] * dd
        pc = np.stack([x, y, -dd], -1).reshape(-1, 3)
        R = Rotation.from_quat(quat_xyzw)
        pw = R.apply(pc + np.array([0.0, 0.0, self.offset_z])) + pos
        bad = ~np.isfinite(dd.reshape(-1)) | (dd.reshape(-1) < 1.0) | (dd.reshape(-1) > 60.0)
        pw[bad] = np.inf
        return pw


def yaw_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)


class PegasusSwarm(core.SwarmCore):
    def __init__(self, seed: int, asset_root: str):
        self.cfg = types.SimpleNamespace(**P.params_dict(), seed=seed)
        self.num_envs, self.device = 1, "cuda:0" if torch.cuda.is_available() else "cpu"
        self.physics_dt = self.cfg.physics_dt
        self.step_dt = self.physics_dt * self.cfg.decimation
        self.max_episode_length = int(round(self.cfg.episode_length_s / self.step_dt))
        self.episode_length_buf = torch.zeros(1, dtype=torch.long, device=self.device)
        self.extras = {}
        torch.manual_seed(seed)
        self._init_mission()
        parts = forest_world(seed)
        self.verts, self.faces = merge(parts)
        self.caster = RayCaster(self.verts, self.faces, self.device)
        self.thermal_starts, self.thermal_dirs = core.thermal_pattern(self.cfg, self.device)
        self.lidar_dirs = core.lidar_pattern(P.LIDAR_SCAN, self.device)
        self.lidar_az = torch.atan2(self.lidar_dirs[:, 1], self.lidar_dirs[:, 0])
        self.trunks = trunk_table(parts, self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed + 3)
        crown = self.cfg.canopy_crown * args.canopy_spread / 1.6
        self.canopy = mission.canopy_mask(self.trunks, self.maps.m, TILE, crown, self.cfg.canopy_closed, gen)

        self.pg = PegasusInterface()
        self.pg.set_world_settings(physics_dt=self.physics_dt, rendering_dt=4 * self.physics_dt)
        self.pg.initialize_world()
        self.world = self.pg.world
        stage = stage_utils.get_current_stage(backend="usd")
        uav_xyz, ugv_xy, ugv_yaw = self._spawn_layout(1)
        self.height = build_scene(stage, parts, np.asarray(P.START_XY))
        self.fire_lights = forest_scene.FireLights(stage, 8)
        ground = self._ground_z(ugv_xy[0])
        self.backends, self.uavs, self.cams = [], [], []
        for i in range(NUM_UAV):
            backend = VelocityBackend(self.cfg)
            backend.alt = float(uav_xyz[0, i, 2])
            config = MultirotorConfig()
            config.backends = [backend]
            config.sensors = []
            config.graphical_sensors = []
            prefix = f"/World/uav_{i}"
            self.uavs.append(Multirotor(prefix, ROBOTS["Iris"], i, uav_xyz[0, i].tolist(), [0.0, 0.0, 0.0, 1.0],
                                        config=config))
            self.backends.append(backend)
            if args.thermal == "camera":
                self.cams.append(ThermalCamera(stage, f"{prefix}/body", args.thermal_res))

        carter = f"{asset_root.rstrip('/')}/Robots/NVIDIA/NovaCarter/nova_carter.usd"
        roots = [f"/World/ugv_{i}" for i in range(NUM_UGV)]
        for p in roots:
            stage_utils.add_reference_to_stage(usd_path=carter, path=p)
            sensors = stage.GetPrimAtPath(p).GetVariantSets().GetVariantSet("Sensors")
            if "None" in sensors.GetVariantNames():
                sensors.SetVariantSelection("None")
        ugv_pos = torch.cat([ugv_xy[0], ground.unsqueeze(-1) + 0.05], dim=-1)
        XformPrim(roots, positions=ugv_pos.cpu().numpy(), orientations=yaw_quat_wxyz(ugv_yaw[0]).cpu().numpy(),
                  reset_xform_op_properties=True)
        self.ugvs = Articulation([f"{p}/chassis_link" for p in roots])
        self.fire_overlay = None
        self.world.reset()
        self.wheels = self.ugvs.get_dof_indices(["joint_wheel_left", "joint_wheel_right"])
        self._read_ugvs()
        self._ugv_vel_w = torch.zeros(1, NUM_UGV, 3, device=self.device)
        self._updates = None
        self._physics_s = 0.0
        self._diag = np.zeros(3)
        self.waypoints = 0
        self._goal_seen = torch.full((NUM_UGV,), -1.0, device=self.device)
        self._reset_mission(torch.zeros(1, dtype=torch.long, device=self.device), ugv_xy, uav_xyz[..., :2])
        self.fire_overlay = FireOverlay(stage, self.fire, self.fire.elev[0])
        idx = np.linspace(0, args.thermal_res - 1, THERMAL_SIDE).round().astype(int)
        self.thermal_rows, self.thermal_cols = idx[::-1].copy(), idx
        self.thermal_source = args.thermal

    def _ground_z(self, xy: torch.Tensor) -> torch.Tensor:
        starts = torch.cat([xy, torch.full_like(xy[..., :1], 50.0)], dim=-1)
        hits = self.caster.cast(starts, torch.tensor([0.0, 0.0, -1.0], device=self.device), 100.0)
        return torch.nan_to_num(hits[..., 2], posinf=0.0)

    def _terrain_heights(self, env_ids, xy):
        return self._ground_z(xy.reshape(-1, 2)).view(xy.shape[:-1])

    def _read_ugvs(self):
        pos, quat = self.ugvs.get_world_poses()
        self._ugv_p = torch.as_tensor(pos.numpy(), device=self.device).view(1, NUM_UGV, 3)
        self._ugv_q = torch.as_tensor(quat.numpy(), device=self.device).view(1, NUM_UGV, 4)

    def _origins(self):
        return torch.zeros(1, 3, device=self.device)

    def _uav_pos(self):
        return torch.tensor(np.stack([u.state.position for u in self.uavs]), dtype=torch.float32,
                            device=self.device).unsqueeze(0)

    def _uav_vel(self):
        return torch.tensor(np.stack([u.state.linear_velocity for u in self.uavs]), dtype=torch.float32,
                            device=self.device).unsqueeze(0)

    def _uav_quat(self):
        q = np.stack([u.state.attitude for u in self.uavs])[:, [3, 0, 1, 2]]
        return torch.tensor(q, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _ugv_pos(self):
        return self._ugv_p

    def _ugv_vel(self):
        return self._ugv_vel_w

    def _ugv_yaw(self):
        return core.yaw_of(self._ugv_q)

    def _ugv_up(self):
        return core.up_of(self._ugv_q)

    def _thermal_hits(self, i):
        if self.thermal_source == "camera" and self.cams:
            s = self.uavs[i].state
            pts = self.cams[i].points(np.asarray(s.position), np.asarray(s.attitude), self.thermal_rows,
                                      self.thermal_cols)
            if pts is not None:
                return torch.tensor(pts, dtype=torch.float32, device=self.device).unsqueeze(0)
        starts = self._uav_pos()[:, i, None, :] + self.thermal_starts
        return self.caster.cast(starts, self.thermal_dirs, self.cfg.thermal_range)

    def thermal_image(self, i, res=64, fov_deg=62.0):
        if self.thermal_source == "camera" and self.cams:
            s = self.uavs[i].state
            pts = self.cams[i].points(np.asarray(s.position), np.asarray(s.attitude))
            if pts is None:
                return np.zeros((args.thermal_res, args.thermal_res), np.float32)
            res = args.thermal_res
        else:
            t = math.tan(math.radians(fov_deg) / 2)
            u = torch.linspace(-t, t, res, device=self.device)
            yy, xx = torch.meshgrid(-u, u, indexing="ij")
            dirs = torch.stack([xx, yy, -torch.ones_like(xx)], -1).reshape(1, -1, 3)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True)
            starts = self._uav_pos()[:, i, None, :].expand(-1, dirs.shape[1], -1).contiguous()
            pts = self.caster.cast(starts, dirs, 80.0)[0].cpu().numpy()
        xy = torch.tensor(pts[:, :2], dtype=torch.float32, device=self.device)
        ok = torch.isfinite(xy).all(-1)
        xy = torch.where(ok.unsqueeze(-1), xy, torch.full_like(xy, 1e6))
        heat = self.fire.sample(xy.unsqueeze(0))[0]
        z = torch.tensor(pts[:, 2], device=self.device)
        ambient = torch.where(ok, 0.15 + 0.02 * torch.nan_to_num(z, posinf=0.0).clamp(-2, 8), torch.zeros_like(z))
        return torch.maximum(heat, ambient).view(res, res).cpu().numpy()

    def _lidar_data(self, i, high):
        z = self.cfg.lidar_heights[int(high)]
        rot = Rotation.from_quat(self._ugv_q[0, i, [1, 2, 3, 0]].cpu().numpy())
        pos = self._ugv_p[:, i] + torch.tensor(rot.apply([0.0, 0.0, z]), dtype=torch.float32, device=self.device)
        starts = pos[:, None, :].expand(-1, len(self.lidar_dirs), -1)
        return self.caster.cast(starts, self.lidar_dirs, self.cfg.lidar_range), pos

    def _lidar_angles(self, i, rays):
        return self.lidar_az[None].expand(1, -1)

    def _after_mission_step(self):
        if self.fire_overlay is not None:
            self.fire_overlay.update()
            heat = self.fire.intensity[0].cpu().numpy()
            zones = sorted(fire_zones(heat, self.fire.centers.cpu().numpy(), 0.1), key=lambda z: -z[1].sum())[:8]
            pts = np.array([z[2] for z in zones]).reshape(-1, 2)
            self.fire_lights.update(pts, self.height(pts), [min(z[1].sum() / 6.0, 1.5) for z in zones])

    def step(self, actions):
        self._set_commands(actions)
        for i, b in enumerate(self.backends):
            b.v_xy = self.uav_cmd[0, i].cpu().numpy().astype(float)
            b.alt = float(self._uav_alt[i])
        left, right = self._wheel_targets()
        targets = torch.stack([left[0], right[0]], dim=-1).cpu().numpy()
        self.ugvs.set_dof_velocity_targets(targets, dof_indices=self.wheels)
        p0 = self._ugv_p.clone()
        t0 = self.world.current_time
        if self._updates is None:
            self.world.step(render=True)
            adv = self.world.current_time - t0
            self._updates = int(np.clip(round(self.step_dt / adv), 1, self.cfg.decimation)) if adv > 0 else self.cfg.decimation // 4
            n = self._updates - 1
        else:
            n = self._updates
        for _ in range(n):
            self.world.step(render=True)
        self._physics_s += self.world.current_time - t0
        wheel = torch.as_tensor(self.ugvs.get_dof_velocities(dof_indices=self.wheels).numpy()).abs().mean().item()
        self._diag += np.array([np.abs(targets).mean(), wheel, 1.0])
        self._read_ugvs()
        self._ugv_vel_w = (self._ugv_p - p0) / self.step_dt
        self.episode_length_buf += 1
        terminated, time_out = self._get_dones()
        g = torch.arange(NUM_UGV, device=self.device)
        stamp = self.maps.goal_t[0, NUM_UAV + g, g]
        self.waypoints += int((stamp > self._goal_seen).sum())
        self._goal_seen = stamp.clone()
        rewards = self._get_rewards()
        return self._get_observations(), rewards, terminated, time_out


VIEW = np.array([-0.32, -0.32, 0.89]) / np.linalg.norm([-0.32, -0.32, 0.89])
FOCAL, APERTURE = 24.0, 20.955
UAV_COLOR, UGV_COLOR, WAY_COLOR, LINK_COLOR = (255, 214, 0), (0, 200, 255), (120, 255, 120), (255, 255, 255)
TRAIL_COLOR = (255, 120, 220)


def make_camera(stage, path, res, focal):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(APERTURE)
    cam.CreateVerticalApertureAttr(APERTURE * res[1] / res[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
    prim = XformPrim(path, reset_xform_op_properties=True)
    rp = rep.create.render_product(path, tuple(res))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rp])
    return prim, rgb


def project(eye, target, pts, width, focal=FOCAL):
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = pts - eye
    depth = rel @ fwd
    f = width * focal / APERTURE
    return np.stack([f * (rel @ right), -f * (rel @ up)], 1) / np.maximum(depth, 1e-3)[:, None], depth > 0.1


def heat_rgb(th):
    th = np.clip(th, 0.0, 1.0)
    return (np.stack([np.clip(3 * th, 0, 1), np.clip(3 * th - 1, 0, 1), np.clip(3 * th - 2, 0, 1)], -1) * 255).astype(
        np.uint8)


def fit(img, h, w):
    rows = np.linspace(0, img.shape[0] - 1, h).astype(int)
    cols = np.linspace(0, img.shape[1] - 1, w).astype(int)
    return img[np.ix_(rows, cols)]


class ChaseVideo:
    def __init__(self, stage, path, res):
        import imageio

        self.res = tuple(res)
        self.cam, self.rgb = make_camera(stage, "/World/chase", self.res, FOCAL)
        self.aerial_res = (res[0] // 3, res[1] // 3)
        self.aerial, self.aerial_rgb = make_camera(stage, "/World/aerial", self.aerial_res, 14.0)
        self.writer = imageio.get_writer(path, fps=10, codec="libx264", quality=6, macro_block_size=8)
        self.target, self.dist, self.eye, self.look = None, 20.0, None, None
        self.phase = 0.0

    def place(self, base):
        uav = base._uav_pos()[0].cpu().numpy()
        ugv = base._ugv_p[0].cpu().numpy()
        pts = np.concatenate([uav[:, :2], ugv[:, :2]])
        centre = np.r_[pts.mean(0), float(ugv[:, 2].mean())]
        spread = np.linalg.norm(pts - pts.mean(0), axis=1).max()
        self.target = centre if self.target is None else 0.92 * self.target + 0.08 * centre
        self.target[:2] = np.clip(self.target[:2], -TILE / 2 + 4.0, TILE / 2 - 4.0)
        self.dist = 0.95 * self.dist + 0.05 * float(np.clip(1.6 * spread + 12.0, 18.0, 36.0))
        self.look = self.target + np.array([0.0, 0.0, 2.0])
        self.eye = self.look + self.dist * VIEW
        self.cam.set_world_poses(positions=self.eye[None], orientations=look_at_quat_wxyz(self.eye, self.look)[None])
        d = uav[0]
        eye = d + np.array([-1.6, -1.6, 1.4])
        tgt = np.array([d[0] + 2.0, d[1] + 2.0, float(base.height(d[None, :2])[0])])
        self.aerial.set_world_poses(positions=eye[None], orientations=look_at_quat_wxyz(eye, tgt)[None])

    def overlay(self, frame, base):
        from PIL import Image, ImageDraw

        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img, "RGBA")
        w, h = img.size
        uav = base._uav_pos()[0].cpu().numpy()
        ugv = base._ugv_p[0].cpu().numpy() + np.array([0.0, 0.0, 0.5])
        est = base.loc.xy[0].cpu().numpy()
        est = np.c_[est, base.height(est) + 0.5]
        goal, ok, _ = base.maps.own_goals(NUM_UAV, base._now(), base.cfg.goal_ttl)
        goal, ok = goal[0].cpu().numpy(), ok[0].cpu().numpy()
        goal3 = np.c_[goal, base.height(goal) + 0.1]
        trail, trail_ok = base.maps.own_trails(NUM_UAV, base._now(), base.cfg.trail_ttl)
        trail, trail_ok = trail[0].cpu().numpy(), trail_ok[0].cpu().numpy()
        links = base.maps.links[0].cpu().numpy()

        def px(p):
            uv, vis = project(self.eye, self.look, np.atleast_2d(p), w)
            return uv + np.array([w / 2, h / 2]), vis

        pu, vu = px(uav)
        pg, vg = px(ugv)
        pe, ve = px(est)
        pw, vw = px(goal3)
        for a in range(NUM_UAV):
            for b in range(NUM_UGV):
                if links[a, NUM_UAV + b] and vu[a] and vg[b]:
                    draw.line([tuple(pu[a]), tuple(pg[b])], fill=(*LINK_COLOR, 70), width=1)
        for b in range(NUM_UGV):
            if trail_ok[b] and ok[b]:
                pts = np.r_[ugv[b:b + 1, :2], trail[b]]
                pt, vt = px(np.c_[pts, base.height(pts) + 0.15])
                for a0, a1, s0, s1 in zip(pt[:-1], pt[1:], vt[:-1], vt[1:]):
                    if s0 and s1:
                        draw.line([tuple(a0), tuple(a1)], fill=(*TRAIL_COLOR, 200), width=2)
            if ok[b] and vw[b] and vg[b]:
                draw.line([tuple(pg[b]), tuple(pw[b])], fill=(*WAY_COLOR, 180), width=2)
                x, y = pw[b]
                draw.polygon([(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)], fill=(*WAY_COLOR, 220),
                             outline=(0, 0, 0, 255))
            if ve[b]:
                x, y = pe[b]
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(*UGV_COLOR, 200), width=1)
        self.phase = (self.phase + 0.08) % 1.0
        marks = [(pu[i], vu[i], f"Iris {i}", UAV_COLOR) for i in range(NUM_UAV)]
        marks += [(pg[i], vg[i], f"Carter {i}", UGV_COLOR) for i in range(NUM_UGV)]
        for (u, v), vis, name, color in marks:
            if not vis or not (-40 < u < w + 40 and -40 < v < h + 40):
                continue
            for k in range(3):
                f = (self.phase + k / 3) % 1.0
                r = 8 + 27 * f
                draw.ellipse((u - r, v - r, u + r, v + r), outline=(*color, int(220 * (1 - f))), width=2)
            draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=(*color, 255), outline=(0, 0, 0, 255))
            draw.line((u + 6, v - 6, u + 16, v - 16), fill=(*color, 230), width=2)
            draw.rectangle((u + 16, v - 27, u + 18 + 7 * len(name), v - 14), fill=(0, 0, 0, 150))
            draw.text((u + 18, v - 27), name, fill=(*color, 255))
        rows = [(UAV_COLOR, "Iris UAV: GPS + thermal camera"), (UGV_COLOR, "Nova Carter under canopy (ring: IMU+LiDAR estimate)"),
                (WAY_COLOR, "fire goal sent by the drones"), (TRAIL_COLOR, "trail the drones scanned through the trees"),
                (LINK_COLOR, "radio link")]
        draw.rectangle((10, h - 22 * len(rows) - 34, 400, h - 10), fill=(0, 0, 0, 150))
        draw.text((20, h - 22 * len(rows) - 28), f"t = {float(base._now()[0]):5.1f} s   burning cells: "
                  f"{int(base.fire.burning()[0].sum())}", fill=(255, 255, 255, 255))
        for k, (color, text) in enumerate(rows):
            y = h - 22 * (len(rows) - k) - 8
            draw.ellipse((20, y, 30, y + 10), fill=(*color, 255))
            draw.text((38, y - 1), text, fill=(255, 255, 255, 255))
        return np.array(img)

    def write(self, base):
        rgb = self.rgb.get_data()
        if rgb is None or np.size(rgb) == 0:
            return
        frame = self.overlay(np.asarray(rgb)[..., :3].astype(np.uint8), base)
        h, w = frame.shape[:2]
        aw, ah = self.aerial_res
        aerial = self.aerial_rgb.get_data()
        x0 = w - aw - 12
        frame[8:ah + 16, x0 - 4:w - 8] = 255
        if aerial is not None and np.size(aerial):
            frame[12:ah + 12, x0:x0 + aw] = fit(np.asarray(aerial)[..., :3].astype(np.uint8), ah, aw)
        side = (aw - 2 * 4) // NUM_UAV
        y0 = ah + 24
        frame[y0 - 4:y0 + side + 4, x0 - 4:w - 8] = 255
        for i in range(NUM_UAV):
            frame[y0:y0 + side, x0 + i * (side + 4):x0 + i * (side + 4) + side] = fit(heat_rgb(base.thermal_image(i)),
                                                                                        side, side)
        self.writer.append_data(frame)

    def close(self):
        self.writer.close()


def policy_runner(checkpoint: str, device: str):
    import gymnasium as gym
    import yaml
    from skrl.utils.runner.torch import Runner

    cfg = yaml.safe_load((SWARM / "agents/skrl_mappo_cfg.yaml").read_text())
    cfg["trainer"]["close_environment_at_exit"] = False
    cfg["agent"]["experiment"]["write_interval"] = 0
    cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    agents = [*P.UAV_NAMES, *P.UGV_NAMES]
    obs = {a: gym.spaces.Box(-np.inf, np.inf, ((P.UAV_OBS if a.startswith("uav") else P.UGV_OBS),)) for a in agents}
    state = gym.spaces.Box(-np.inf, np.inf, (NUM_UAV * P.UAV_OBS + NUM_UGV * P.UGV_OBS,))
    env = types.SimpleNamespace(
        num_envs=1, num_agents=len(agents), max_num_agents=len(agents), device=torch.device(device),
        possible_agents=agents, agents=agents, observation_spaces=obs, state_spaces={a: state for a in agents},
        action_spaces={a: gym.spaces.Box(-1.0, 1.0, (2,)) for a in agents},
        observation_space=lambda a: obs[a], action_space=lambda a: gym.spaces.Box(-1.0, 1.0, (2,)),
        state_space=lambda a: state, close=lambda: None,
    )
    runner = Runner(env, cfg)
    runner.agent.load(checkpoint)
    runner.agent.set_running_mode("eval")
    return runner


def map_stats(base) -> dict:
    ev = base.maps.team_evidence()[0]
    occ, free = ev >= 3, ev <= -2
    truth = classical.occupancy(base.trunks, TILE)[0]
    near = classical.inflate(truth[None], 0.3)[0]
    return dict(trees=int(base.trunks.shape[1]), map_known=float((occ | free).float().mean()),
                map_trunk_cells_found=float((occ & truth).sum() / truth.sum().clamp(min=1)),
                map_false_obstacles=float((occ & ~near).sum() / occ.sum().clamp(min=1)),
                canopy_closed=float(base.canopy.float().mean()), stuck_calls=float(base.stuck_count[0]),
                map_tree_tops_from_air=int((ev >= 3).logical_and(
                    base.maps.team_evidence(slice(NUM_UAV, None))[0] < 3).sum()))


def frame(base, planner) -> dict:
    f = base.map_frame(0, planner)
    f["uav_quat"] = base._uav_quat()[0].cpu().numpy()
    f["ugv_quat"] = base._ugv_q[0].cpu().numpy()
    f["uav_est"] = base._uav_est()[0].cpu().numpy()
    f["fire"] = base.fire.intensity[0].cpu().numpy().astype(np.float16)
    f["ugv_cmd"] = base.ugv_cmd[0].cpu().numpy()
    f["ugv_lidar"] = base._lidar()[0].cpu().numpy()
    f["ugv_world"] = base._ugv_p[0].cpu().numpy()
    return f


def main():
    os.makedirs(args.out, exist_ok=True)
    base = PegasusSwarm(args.seed, args.asset_root)
    agents = [*P.UAV_NAMES, *P.UGV_NAMES]
    planner = runner = None
    if args.method == "policy":
        if not args.checkpoint:
            raise SystemExit("--method policy needs --checkpoint")
        runner = policy_runner(args.checkpoint, base.device)
    elif args.method != "random":
        planner = classical.Planner(args.method, TILE, base.device, seed=args.seed)
    video = None
    if args.video:
        video = ChaseVideo(stage_utils.get_current_stage(backend="usd"),
                           os.path.join(args.out, f"pegasus_{args.method}.mp4"), args.video_res)
    obs = base._get_observations()
    frames, every = [], max(1, args.frame_every)
    t0, step = time.time(), 0
    for step in range(args.steps):
        if not app.is_running():
            break
        with torch.no_grad():
            if planner is not None:
                ugv, uav = planner.act(base.team_state())
                actions = {**{f"uav_{i}": uav[:, i] for i in range(NUM_UAV)},
                           **{f"ugv_{i}": ugv[:, i] for i in range(NUM_UGV)}}
            elif runner is not None:
                out = runner.agent.act(obs, timestep=0, timesteps=0)
                actions = {a: out[-1][a].get("mean_actions", out[0][a]) for a in agents}
            else:
                actions = {a: 2 * torch.rand(1, 2, device=base.device) - 1 for a in agents}
        if video is not None:
            video.place(base)
        obs, _, terminated, time_out = base.step(actions)
        if video is not None:
            video.write(base)
        if step % every == 0:
            frames.append(frame(base, planner))
        if bool(terminated[agents[0]][0]) or bool(time_out[agents[0]][0]):
            break
    wall = time.time() - t0
    if video is not None:
        video.close()
    metrics = {k: float(torch.as_tensor(v).flatten()[0]) for k, v in base.metrics().items()}
    metrics.update(method=args.method, steps=step + 1, wall_s=wall, sim_s=float(base._now()[0]),
                   realtime=float(base._now()[0]) / max(wall, 1e-6), seed=args.seed, thermal=args.thermal,
                   backend="isaacsim6.2+pegasus", uav="Iris", ugv="NovaCarter", physics_s=float(base._physics_s),
                   updates_per_step=base._updates, waypoints_received=base.waypoints,
                   lariad=bool(args.lariad_root and os.path.isdir(args.lariad_root)), wheel_cmd=float(base._diag[0] / max(base._diag[2], 1)),
                   wheel_vel=float(base._diag[1] / max(base._diag[2], 1)),
                   ugv_z=base._ugv_p[0, :, 2].tolist(), ugv_up=base._ugv_up()[0].tolist(),
                   **map_stats(base))
    with open(os.path.join(args.out, f"pegasus_{args.method}.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    data = {k: np.stack([f[k] for f in frames]) for k in frames[0] if k != "t"}
    np.savez_compressed(os.path.join(args.out, f"pegasus_{args.method}.npz"), **data,
                        t=np.array([f["t"] for f in frames]), dt=every * base.step_dt, verts=base.verts,
                        faces=base.faces, fire_centers=base.fire.centers.cpu().numpy(),
                        wind=base.wind[0].cpu().numpy(), suppress_radius=base.cfg.suppress_radius)
    print(json.dumps(metrics, indent=2))
    base.world.stop()
    if not args.no_map:
        import shutil

        import map_video

        npz = os.path.join(args.out, f"pegasus_{args.method}.npz")
        out = os.path.join(args.out, f"pegasus_{args.method}_map.mp4")
        shutil.rmtree(map_video.render(npz, out, f"Isaac Sim 6.2 + Pegasus: {args.method}"), ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"error_{args.method}.txt"), "w") as fh:
            traceback.print_exc(file=fh)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
