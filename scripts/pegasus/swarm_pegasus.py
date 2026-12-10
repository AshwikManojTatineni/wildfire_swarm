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
parser.add_argument("--thermal", choices=["camera", "rays"], default="camera",
                    help="camera: RTX depth camera under each Iris; rays: warp rays like the Isaac Lab sensor.")
parser.add_argument("--thermal_res", type=int, default=128, help="Thermal camera resolution (square).")
parser.add_argument("--no_canopy", action="store_true", help="Leave out the visual tree crowns.")
parser.add_argument("--video", action="store_true", help="Write a chase-camera RGB + thermal video.")
parser.add_argument("--video_res", type=int, nargs=2, default=[1280, 720])
parser.add_argument("--frame_every", type=int, default=1, help="Mission steps between replay frames.")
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
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation, XformPrim
from pegasus.simulator.logic.backends.backend import Backend, BackendConfig
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.params import ROBOTS


def swarm_modules():
    name = "ncr_swarm"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(SWARM)]
        sys.modules[name] = pkg
    return {m: importlib.import_module(f"{name}.{m}") for m in ("swarm_core", "swarm_params", "classical", "forest")}


M = swarm_modules()
core, P, classical = M["swarm_core"], M["swarm_params"], M["classical"]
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


def canopy_meshes(parts):
    import trimesh

    out = []
    for v, _ in parts[1:]:
        lo, hi = v.min(0), v.max(0)
        h = hi[2] - lo[2]
        if h < 2.0:
            continue
        r = (hi[0] - lo[0]) / 2
        x, y = (lo[:2] + hi[:2]) / 2
        if r / h > 0.03:
            crown = trimesh.creation.cone(radius=0.28 * h, height=0.65 * h, sections=10)
            crown.apply_translation((x, y, hi[2] - 0.7 * h))
        else:
            crown = trimesh.creation.icosphere(subdivisions=1, radius=0.22 * h)
            crown.apply_translation((x, y, hi[2] - 0.15 * h))
        out.append((np.asarray(crown.vertices, np.float32), np.asarray(crown.faces, np.int64)))
    return out


def build_scene(stage, parts, canopy):
    ground_mat = preview_material(stage, "/World/Looks/ground", (0.24, 0.2, 0.12), 0.95)
    bark = preview_material(stage, "/World/Looks/bark", (0.28, 0.2, 0.13), 0.9)
    leaves = preview_material(stage, "/World/Looks/leaves", (0.1, 0.25, 0.08), 0.85)
    add_mesh(stage, "/World/ground/terrain", *parts[0], material=ground_mat)
    if len(parts) > 1:
        add_mesh(stage, "/World/ground/trees", *merge(parts[1:]), material=bark)
    if canopy:
        crowns = canopy_meshes(parts)
        if crowns:
            add_mesh(stage, "/World/Visuals/crowns", *merge(crowns), material=leaves, collide=False)
    phys = UsdShade.Material.Define(stage, "/World/Looks/ground_physics")
    api = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
    api.CreateStaticFrictionAttr(1.0)
    api.CreateDynamicFrictionAttr(1.0)
    PhysxSchema.PhysxMaterialAPI.Apply(phys.GetPrim())
    for p in ("/World/ground/terrain", "/World/ground/trees"):
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid():
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Sky")).CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Sun"))
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(1.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.93, 0.8))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 20.0, 30.0))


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

        self.pg = PegasusInterface()
        self.pg.set_world_settings(physics_dt=self.physics_dt, rendering_dt=4 * self.physics_dt)
        self.pg.initialize_world()
        self.world = self.pg.world
        stage = stage_utils.get_current_stage(backend="usd")
        build_scene(stage, parts, not args.no_canopy)

        uav_xyz, ugv_xy, ugv_yaw = self._spawn_layout(1)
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
            if args.thermal == "camera" or args.video:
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

    def thermal_image(self, i):
        s = self.uavs[i].state
        pts = self.cams[i].points(np.asarray(s.position), np.asarray(s.attitude))
        if pts is None:
            return np.zeros((args.thermal_res, args.thermal_res), np.float32)
        xy = torch.tensor(pts[:, :2], dtype=torch.float32, device=self.device)
        ok = torch.isfinite(xy).all(-1)
        xy = torch.where(ok.unsqueeze(-1), xy, torch.full_like(xy, 1e6))
        heat = self.fire.sample(xy.unsqueeze(0))[0]
        z = torch.tensor(pts[:, 2], device=self.device)
        ambient = torch.where(ok, 0.15 + 0.02 * torch.nan_to_num(z, posinf=0.0).clamp(-2, 8), torch.zeros_like(z))
        return torch.maximum(heat, ambient).view(args.thermal_res, args.thermal_res).cpu().numpy()

    def _lidar_data(self, i, high):
        z = self.cfg.lidar_heights[int(high)]
        rot = Rotation.from_quat(self._ugv_q[0, i, [1, 2, 3, 0]].cpu().numpy())
        pos = self._ugv_p[:, i] + torch.tensor(rot.apply([0.0, 0.0, z]), dtype=torch.float32, device=self.device)
        starts = pos[:, None, :].expand(-1, len(self.lidar_dirs), -1)
        return self.caster.cast(starts, self.lidar_dirs, self.cfg.lidar_range), pos

    def _after_mission_step(self):
        if self.fire_overlay is not None:
            self.fire_overlay.update()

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
        rewards = self._get_rewards()
        return self._get_observations(), rewards, terminated, time_out


class ChaseVideo:
    def __init__(self, stage, path, res):
        import imageio

        UsdGeom.Camera.Define(stage, "/World/chase").CreateFocalLengthAttr(18.0)
        self.cam = XformPrim("/World/chase", reset_xform_op_properties=True)
        self.rp = rep.create.render_product("/World/chase", tuple(res))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach([self.rp])
        self.writer = imageio.get_writer(path, fps=10, codec="libx264", quality=8, macro_block_size=8)
        self.eye = None

    def place(self, base):
        target = torch.cat([base._uav_pos()[0, :, :2], base._ugv_p[0, :, :2]]).mean(0).cpu().numpy()
        eye = np.array([target[0] - 12.0, target[1] - 12.0, 14.0])
        self.eye = eye if self.eye is None else 0.9 * self.eye + 0.1 * eye
        q = look_at_quat_wxyz(self.eye, [target[0], target[1], 0.0])
        self.cam.set_world_poses(positions=self.eye[None], orientations=q[None])

    def write(self, base):
        rgb = self.rgb.get_data()
        if rgb is None or np.size(rgb) == 0:
            return
        frame = np.asarray(rgb)[..., :3].astype(np.uint8)
        h = frame.shape[0] // 3
        for i in range(len(base.cams)):
            th = base.thermal_image(i)
            th = np.clip(th, 0.0, 1.0)
            color = np.stack([np.clip(3 * th, 0, 1), np.clip(3 * th - 1, 0, 1), np.clip(3 * th - 2, 0, 1)], -1)
            tile = (color * 255).astype(np.uint8)
            idx = np.linspace(0, tile.shape[0] - 1, h).astype(int)
            tile = tile[np.ix_(idx, idx)]
            frame[i * h:(i + 1) * h, -h:] = tile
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
                   updates_per_step=base._updates, wheel_cmd=float(base._diag[0] / max(base._diag[2], 1)),
                   wheel_vel=float(base._diag[1] / max(base._diag[2], 1)),
                   ugv_z=base._ugv_p[0, :, 2].tolist(), ugv_up=base._ugv_up()[0].tolist())
    with open(os.path.join(args.out, f"pegasus_{args.method}.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    data = {k: np.stack([f[k] for f in frames]) for k in frames[0] if k != "t"}
    np.savez_compressed(os.path.join(args.out, f"pegasus_{args.method}.npz"), **data,
                        t=np.array([f["t"] for f in frames]), dt=every * base.step_dt, verts=base.verts,
                        faces=base.faces, fire_centers=base.fire.centers.cpu().numpy(),
                        wind=base.wind[0].cpu().numpy(), suppress_radius=base.cfg.suppress_radius)
    print(json.dumps(metrics, indent=2))
    base.world.stop()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "error.txt"), "w") as fh:
            traceback.print_exc(file=fh)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
