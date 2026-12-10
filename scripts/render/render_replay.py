import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Render a recorded swarm replay with an RTX camera.")
parser.add_argument("--replay", type=str, default="logs/replay/replay.npz")
parser.add_argument("--out", type=str, default="logs/replay/swarm.mp4")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--subframes", type=int, default=4, help="Extra renders per frame to settle RTX noise.")
parser.add_argument("--quality", choices=["path", "realtime"], default="path",
                    help="path: accumulated path tracing with the OptiX denoiser; realtime: RTX real-time mode.")
parser.add_argument("--spp", type=int, default=16, help="Path-tracing samples per pixel per render call.")
parser.add_argument("--flame_slots", type=int, default=24, help="Most Flow flame emitters shown at once.")
parser.add_argument("--no_flow", action="store_true", default=False, help="Skip Omniverse Flow flames.")
parser.add_argument("--smoke", type=float, default=0.1, help="Scale on the Flow preset's smoke (0 = flames only).")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

import glob

import numpy as np
import torch
from PIL import Image, ImageDraw

from scene import fire_zones, ground_lookup, split_scene, surround_ground, surround_items

import isaaclab.sim as sim_utils
from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils import instantiate
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

HOT = 0.1
VIEW = np.array([-0.32, -0.32, 0.89])
DRONE_VIEW = np.array([-0.5, -0.5, 0.35])
BARK = (0.24, 0.15, 0.08)
LEAVES = (0.10, 0.26, 0.08)
TREES = {"birch": (("Gray_Birch/Gray_Birch.usd",), 0.020),
         "spruce": (("Norway_Spruce/Norway_Spruce.usd", "Douglas_Fir/Douglas_Fir.usd"), 0.035),
         "pine": (("Douglas_Fir/Douglas_Fir.usd",), 0.028)}
ROCK, BUSH, BLUEBERRY, GRASS = ("Rock_obj/Rock.usd", "Bush_obj/Bush.usd", "Blueberry_obj/Blueberry.usd",
                                "Grass_Short_B/Grass_Short_B.usd")
VEG_HEIGHT = {BUSH: 1.766, BLUEBERRY: 0.387, GRASS: 0.327}
LARIAD = os.environ.get("NCR_LARIAD_ROOT", "")
VEG_DENSITY, GRASS_DENSITY = 30.0, 20.0
CLUSTER_CHANCE, CLUSTER_SIZE, CLUSTER_RADIUS = 0.3, (5, 15), 0.15
VEG_XY, VEG_Z = (0.7, 1.1), (0.8, 1.0)
CLEARING = 3.0
RING = 12.0
FOCAL, APERTURE = 24.0, 20.955
UAV_COLOR, UGV_COLOR = (255, 214, 0), (0, 200, 255)
FLOW_SETTINGS = {
    "/rtx/flow/enabled": True,
    "/rtx/flow/pathTracingEnabled": True,
    "/rtx/flow/rayTracedReflectionsEnabled": True,
    "/rtx/flow/rayTracedTranslucencyEnabled": True,
    "/rtx/flow/rayTracedShadowsEnabled": True,
    "/rtx/flow/compositeEnabled": True,
}
FLOW_LENGTHS = ("radius", "halfSize", "densityCellSize", "gravity", "velocity", "position")


def add_mesh(path, verts, faces, **material):
    from pxr import UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(sim_utils.get_current_stage(), path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mat = sim_utils.PreviewSurfaceCfg(**material)
    mat.func(f"{path}_material", mat)
    sim_utils.bind_visual_material(path, f"{path}_material")
    return mesh


def yaw_xyzw(a):
    return (0.0, 0.0, float(np.sin(a / 2)), float(np.cos(a / 2)))


def world_size(path):
    from pxr import Usd, UsdGeom

    prim = sim_utils.get_current_stage().GetPrimAtPath(path)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
    return np.zeros(3) if box.IsEmpty() else np.array(box.GetSize())


class Library:
    def __init__(self, names):
        from pxr import Usd, UsdGeom

        self.stage = sim_utils.get_current_stage()
        self.size, self.path = {}, {}
        UsdGeom.Xform.Define(self.stage, "/World/Prototypes")
        for i, name in enumerate(dict.fromkeys(names)):
            path = f"/World/Prototypes/P{i}"
            UsdGeom.Xform.Define(self.stage, path)
            model = UsdGeom.Xform.Define(self.stage, f"{path}/Model").GetPrim()
            model.GetReferences().AddReference(f"{LARIAD}/{name}")
            for attr in model.GetAttributes():
                if "unitsResolve" in attr.GetName():
                    model.RemoveProperty(attr.GetName())
            UsdGeom.Xformable(model).ClearXformOpOrder()
            for prim in Usd.PrimRange(model):
                for schema in prim.GetAppliedSchemas():
                    if schema.startswith(("Physics", "Physx")):
                        prim.RemoveAppliedSchema(schema)
            size = world_size(path)
            print(f"[RENDER] {name}: size {np.round(size, 3).tolist()}")
            if size[2] > 1e-6:
                self.size[name], self.path[name] = size, path
            else:
                self.stage.RemovePrim(path)
        UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Prototypes")).MakeInvisible()

    def place(self, path, name, pos, yaw, scale):
        from pxr import Gf, UsdGeom

        prim = self.stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddInternalReference(self.path[name])
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(x) for x in pos)))
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(np.cos(yaw / 2)), 0.0, 0.0,
                                                                         float(np.sin(yaw / 2))))
        xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(x) for x in scale)))


def add_trees(lib, trees):
    rng = np.random.default_rng(0)
    bark = sim_utils.PreviewSurfaceCfg(diffuse_color=BARK, roughness=0.9)
    for i, (species, xy, base, h, r) in enumerate(trees):
        path, yaw = f"/World/Trees/Tree_{i}", rng.uniform(0, 2 * np.pi)
        name = next((m for m in TREES[species][0] if m in lib.size), None)
        if name:
            s = h / lib.size[name][2]
            lib.place(path, name, (xy[0], xy[1], base), yaw, (s, s, s))
            continue
        trunk = sim_utils.CylinderCfg(radius=r, height=h, axis="Z", visual_material=bark)
        trunk.func(f"{path}_trunk", trunk, translation=(float(xy[0]), float(xy[1]), base + h / 2))
        crown = sim_utils.ConeCfg(radius=1.0 + 2.0 * r, height=3.5, axis="Z",
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=LEAVES, roughness=0.8))
        crown.func(f"{path}_crown", crown, translation=(float(xy[0]), float(xy[1]), base + h - 0.3))


def add_rocks(lib, verts, rocks):
    if ROCK not in lib.size:
        if rocks:
            add_mesh("/World/RockMesh", verts, np.concatenate([r[0] for r in rocks]),
                     diffuse_color=(0.33, 0.32, 0.30), roughness=0.95)
        return
    rng = np.random.default_rng(1)
    for i, (_, xy, z0, r) in enumerate(rocks):
        s = 2.0 * r / lib.size[ROCK][:2].max()
        lib.place(f"/World/Rocks/Rock_{i}", ROCK, (xy[0], xy[1], z0 + 0.3 * r), rng.uniform(0, 2 * np.pi), (s, s, s))


def free_spots(rng, n, lo, hi, blocked, gap):
    pts = rng.uniform(lo * 0.98, hi * 0.98, size=(n, 2))
    if len(blocked):
        d = np.sqrt(((pts[:, None, :] - blocked[None, :, :2]) ** 2).sum(-1)) - blocked[None, :, 2]
        pts = pts[d.min(axis=1) > gap]
    return pts


def add_vegetation(lib, height, lo, hi, trees, rocks, path_xy, start_xy):
    rng = np.random.default_rng(2)
    area = float(np.prod(hi - lo))
    blocked = np.array([[t[1][0], t[1][1], t[4]] for t in trees] + [[r[1][0], r[1][1], r[3]] for r in rocks]
                       + [[p[0], p[1], 0.3] for p in path_xy] + [[start_xy[0], start_xy[1], CLEARING]]).reshape(-1, 3)

    def put(path, name, xy, dz=0.0, patch=1.0):
        if name not in lib.size:
            return 0
        k = VEG_HEIGHT[name] / lib.size[name][2]
        sxy, sz = rng.uniform(*VEG_XY), rng.uniform(*VEG_Z)
        z = float(height(xy[None])[0]) + dz
        lib.place(path, name, (xy[0], xy[1], z), rng.uniform(0, 2 * np.pi), (k * sxy, k * sxy, k * sxy * sz))
        return 1

    placed = 0
    for i, c in enumerate(free_spots(rng, int(VEG_DENSITY * area / 100), lo, hi, blocked, 0.4)):
        if rng.random() < CLUSTER_CHANCE:
            group = c + rng.normal(0, CLUSTER_RADIUS, size=(rng.integers(*CLUSTER_SIZE, endpoint=True), 2))
            placed += sum(put(f"/World/Vegetation/Veg_{i}_{j}", BLUEBERRY, xy) for j, xy in enumerate(group))
        else:
            placed += put(f"/World/Vegetation/Veg_{i}", BUSH, c)
    for i, xy in enumerate(free_spots(rng, int(GRASS_DENSITY * area / 100), lo, hi, blocked[: len(trees)], 0.2)):
        placed += put(f"/World/Grass/Grass_{i}", GRASS, xy, dz=-0.05)
    print(f"[RENDER] vegetation: {placed} bushes, blueberries and grass patches")


def ground_material(path):
    from pxr import Sdf, UsdShade

    stage = sim_utils.get_current_stage()
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    for name, tex in (("diffuse_texture", "Albedo"), ("normalmap_texture", "Normal"),
                      ("ao_texture", "AmbientOcclusion"), ("reflectionroughness_texture", "Roughness")):
        texture = Sdf.AssetPath(f"{LARIAD}/textures/Steinwurzel_{tex}.tif")
        shader.CreateInput(name, Sdf.ValueTypeNames.Asset).Set(texture)
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("ao_to_diffuse", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    return path


def fire_boxes(n):
    corners = np.array([[x, y, z] for z in (0, 1) for y in (-0.5, 0.5) for x in (-0.5, 0.5)], dtype=np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    faces = (tris[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return corners, faces


def fire_points(corners, centers, base, heat, height=1.2):
    h = np.where(heat > HOT, 0.1 + height * heat, 0.0)[:, None, None]
    size = np.where(heat > HOT, 0.9, 0.0)[:, None, None]
    pts = corners[None] * np.concatenate([size, size, h], axis=-1)
    pts[..., :2] += centers[:, None, :]
    pts[..., 2] += base[:, None] - 0.1
    return pts.reshape(-1, 3)


def xyzw(q):
    return q[..., [1, 2, 3, 0]]


def place(robot, pos, quat, joints, order):
    dev = robot.device
    pose = torch.tensor(np.concatenate([pos, xyzw(quat)])[None], dtype=torch.float32, device=dev)
    robot.write_root_pose_to_sim_index(root_pose=pose)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
    robot.write_joint_position_to_sim_index(position=torch.tensor(joints[order][None], dtype=torch.float32, device=dev))


def aim(camera, eye, target, device):
    camera.set_world_poses_from_view(torch.tensor(eye[None], dtype=torch.float32, device=device),
                                     torch.tensor(target[None], dtype=torch.float32, device=device))


def make_camera(path, height, width, focal, renderer):
    sim_utils.create_prim(f"{path}Rig", "Xform")
    return instantiate(CameraCfg(
        prim_path=f"{path}Rig/Camera",
        update_period=0,
        height=height,
        width=width,
        data_types=["rgb"],
        renderer_cfg=renderer,
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal, clipping_range=(0.05, 1.0e3)),
    ))


def renderer_cfg():
    if args_cli.quality == "realtime":
        return IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(
            antialiasing_mode="DLAA", enable_dl_denoiser=True, samples_per_pixel=8, max_bounces=6,
            enable_ambient_occlusion=True, enable_global_illumination=True, enable_reflections=True,
            enable_translucency=True, carb_settings=FLOW_SETTINGS,
        ))
    total = args_cli.spp * (args_cli.subframes + 1)
    return IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(
        enable_reflections=True, enable_translucency=True, carb_settings={
            "/rtx/rendermode": "PathTracing",
            "/rtx/pathtracing/spp": args_cli.spp,
            "/rtx/pathtracing/totalSpp": total,
            "/rtx/pathtracing/maxBounces": 6,
            "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 6,
            "/rtx/pathtracing/optixDenoiser/enabled": True,
            "/rtx/pathtracing/fireflyFilter/enabled": True,
            "/rtx/resetPtAccumOnAnimTimeChange": True,
            **FLOW_SETTINGS,
        },
    ))


def spread_pick(points, weight, count, gap):
    order, keep = np.argsort(-weight), []
    for i in order:
        if weight[i] <= 0 or len(keep) == count:
            break
        if all(np.linalg.norm(points[i] - points[j]) >= gap for j in keep):
            keep.append(i)
    return keep


class Flames:
    def __init__(self, slots):
        from pxr import Gf, Usd, UsdGeom

        from isaaclab.sim.utils import enable_extension, get_extension_path

        self.stage = sim_utils.get_current_stage()
        enable_extension("omni.flowusd")
        root = get_extension_path("omni.flowusd")
        files = sorted(glob.glob(f"{root}/**/*.usd*", recursive=True))
        print(f"[RENDER] Flow extension at {root}, {len(files)} USD files")
        fire = [f for f in files if "fire" in os.path.basename(f).lower()]
        if not fire:
            raise RuntimeError(f"no fire preset among {[os.path.basename(f) for f in files][:40]}")
        preset = min(fire, key=len)
        scale = UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(preset)) / UsdGeom.GetStageMetersPerUnit(self.stage)
        print(f"[RENDER] Flow preset {preset}, unit scale {scale}")
        base = self.stage.DefinePrim("/World/Flames/Preset", "Xform")
        base.GetReferences().AddReference(preset)
        prims = list(Usd.PrimRange(base))
        print("[RENDER] Flow prims: " + ", ".join(f"{p.GetName()}:{p.GetTypeName()}" for p in prims))
        for prim in prims:
            for attr in prim.GetAttributes():
                value = attr.Get()
                if scale != 1.0 and value is not None and attr.GetName().split(":")[-1] in FLOW_LENGTHS:
                    attr.Set(value * scale)
                leaf = attr.GetName().split(":")[-1]
                if leaf == "densityCellSize":
                    attr.Set(0.08)
                if leaf in ("smokePerBurn", "smoke") and value is not None:
                    attr.Set(value * args_cli.smoke)
        template = next(p for p in prims if "emitter" in p.GetTypeName().lower())
        self.emitters, self.xforms = [], []
        for i in range(slots):
            xform = UsdGeom.Xform.Define(self.stage, f"/World/Flames/Zone_{i}")
            self.xforms.append(xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))
            self.xforms[-1].Set(Gf.Vec3d(0.0, 0.0, -50.0))
            emitter = self.stage.DefinePrim(f"/World/Flames/Zone_{i}/Emitter", template.GetTypeName())
            for attr in template.GetAttributes():
                value = attr.Get()
                if value is not None:
                    emitter.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(value)
            self.emitters.append(emitter)
            self._set(emitter, "enabled", False)
        self._set(template, "enabled", False)
        print(f"[RENDER] Flow flames: {slots} emitters of type {template.GetTypeName()}")

    @staticmethod
    def _set(prim, name, value):
        attr = prim.GetAttribute(name)
        if attr:
            attr.Set(value)

    def update(self, cells, base, flame):
        from pxr import Gf

        for i, (emitter, op) in enumerate(zip(self.emitters, self.xforms)):
            on = i < len(cells)
            if on:
                c = cells[i]
                op.Set(Gf.Vec3d(float(c[0]), float(c[1]), float(base[i]) + 0.15))
                self._set(emitter, "radius", float(np.clip(0.35 + 0.3 * flame[i], 0.35, 1.2)))
                self._set(emitter, "position", Gf.Vec3f(0.0, 0.0, 0.0))
            self._set(emitter, "enabled", on)


class FireLights:
    def __init__(self, count):
        from pxr import Gf, UsdGeom, UsdLux

        stage = sim_utils.get_current_stage()
        self.lights, self.ops = [], []
        for i in range(count):
            light = UsdLux.SphereLight.Define(stage, f"/World/FireLights/Light_{i}")
            light.CreateRadiusAttr(0.4)
            light.CreateColorAttr(Gf.Vec3f(1.0, 0.45, 0.12))
            light.CreateIntensityAttr(0.0)
            self.lights.append(light)
            self.ops.append(UsdGeom.Xformable(light).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))

    def update(self, points, base, power):
        from pxr import Gf

        for i, (light, op) in enumerate(zip(self.lights, self.ops)):
            on = i < len(points)
            light.GetIntensityAttr().Set(float(60000.0 * power[i]) if on else 0.0)
            if on:
                op.Set(Gf.Vec3d(float(points[i][0]), float(points[i][1]), float(base[i]) + 1.2))


def project(eye, target, pts, width, height):
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = pts - eye
    depth = rel @ forward
    f = width * FOCAL / APERTURE
    u = width / 2 + f * (rel @ right) / np.maximum(depth, 1e-3)
    v = height / 2 - f * (rel @ up) / np.maximum(depth, 1e-3)
    return np.stack([u, v], axis=1), depth > 0.1


def draw_signals(img, pix, ok, names, colors, phase):
    draw = ImageDraw.Draw(img, "RGBA")
    for (u, v), visible, name, color in zip(pix, ok, names, colors):
        if not visible or not (-40 < u < img.width + 40 and -40 < v < img.height + 40):
            continue
        for k in range(3):
            r = 8 + 9 * ((phase + k / 3) % 1.0) * 3
            alpha = int(220 * (1 - ((phase + k / 3) % 1.0)))
            draw.ellipse((u - r, v - r, u + r, v + r), outline=(*color, alpha), width=2)
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=(*color, 255), outline=(0, 0, 0, 255))
        draw.line((u + 6, v - 6, u + 16, v - 16), fill=(*color, 230), width=2)
        draw.rectangle((u + 16, v - 27, u + 16 + 7 * len(name), v - 14), fill=(0, 0, 0, 150))
        draw.text((u + 18, v - 27), name, fill=(*color, 255))


def legend(img):
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle((10, img.height - 52, 260, img.height - 10), fill=(0, 0, 0, 140))
    draw.ellipse((20, img.height - 44, 30, img.height - 34), fill=(*UAV_COLOR, 255))
    draw.text((38, img.height - 45), "UAV signal (thermal drone)", fill=(255, 255, 255, 255))
    draw.ellipse((20, img.height - 28, 30, img.height - 18), fill=(*UGV_COLOR, 255))
    draw.text((38, img.height - 29), "AMR signal (under canopy)", fill=(255, 255, 255, 255))


def compose(main, inset):
    frame = main.clone()
    h, w = inset.shape[:2]
    frame[8:h + 16, -w - 16:-8] = 255
    frame[12:h + 12, -w - 12:-12] = inset
    return frame


def main():
    rp = np.load(args_cli.replay)
    dt = float(rp["dt"])
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 240, device=args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        from pxr import Vt

        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
        from isaaclab_assets.robots.quadcopter import CRAZYFLIE_CFG

        robots = os.environ.get("NCR_ASSET_ROOT", ISAAC_NUCLEUS_DIR) + "/Robots"
        sim = sim_utils.SimulationContext(sim_cfg)
        verts, faces = rp["verts"], rp["faces"]
        ground, trees, rocks = split_scene(verts, faces)
        lariad = os.path.isdir(LARIAD)
        source = LARIAD if lariad else "missing"
        print(f"[RENDER] scene: {len(trees)} trees, {len(rocks)} rocks, LARIAD assets: {source}")
        half = rp["fire"].shape[-1] * float(rp["fire_centers"][1, 0, 0] - rp["fire_centers"][0, 0, 0]) / 2
        g_verts, g_faces = surround_ground(verts, ground, half, RING)
        add_mesh("/World/Ground", g_verts, g_faces, diffuse_color=(0.24, 0.28, 0.13), roughness=1.0)
        height = ground_lookup(g_verts, g_faces)
        print(f"[RENDER] forest tile mirrored {RING:.0f} m past each edge so the camera never sees past it")
        if lariad:
            sim_utils.bind_visual_material("/World/Ground", ground_material("/World/GroundMaterial"))
        n = rp["fire"].shape[-1]
        centers = rp["fire_centers"].reshape(-1, 2)
        fire_base = height(centers)
        corners, fire_faces = fire_boxes(len(centers))
        heat = rp["fire"][0].reshape(-1).astype(np.float32)
        fire = add_mesh("/World/Fire", fire_points(corners, centers, fire_base, heat), fire_faces,
                        diffuse_color=(1.0, 0.25, 0.0), emissive_color=(1.0, 0.35, 0.0))
        hdr = f"{LARIAD}/textures/autumn_park_2k.hdr"
        sky = (sim_utils.DomeLightCfg(intensity=1000.0, texture_file=hdr, texture_format="latlong") if lariad
               else sim_utils.DomeLightCfg(intensity=900.0, color=(0.7, 0.8, 1.0)))
        sky.func("/World/Sky", sky)
        sun = sim_utils.DistantLightCfg(intensity=1000.0, color=(1.0, 0.93, 0.8), angle=1.0)
        sun.func("/World/Sun", sun, orientation=(0.35, 0.2, 0.0, 0.91))

        cf2x = CRAZYFLIE_CFG.spawn.replace(usd_path=f"{robots}/Bitcraze/Crazyflie/cf2x.usd")
        uav_pos, uav_quat, uav_joint = (rp[k] if rp[k].ndim == 3 else rp[k][:, None]
                                        for k in ("uav_pos", "uav_quat", "uav_joint"))
        uavs = [Articulation(CRAZYFLIE_CFG.replace(prim_path=f"/World/UAV_{i}", spawn=cf2x))
                for i in range(uav_pos.shape[1])]
        carter = ArticulationCfg(
            spawn=sim_utils.UsdFileCfg(usd_path=f"{robots}/NVIDIA/NovaCarter/nova_carter.usd",
                                       activate_contact_sensors=False),
            actuators={"joints": ImplicitActuatorCfg(joint_names_expr=["joint_.*"], stiffness=None, damping=None)},
        )
        ugvs = [Articulation(carter.replace(prim_path=f"/World/UGV_{i}")) for i in range(rp["ugv_pos"].shape[1])]

        renderer = renderer_cfg()
        camera = make_camera("/World/Main", args_cli.height, args_cli.width, FOCAL, renderer)
        drone_cam = make_camera("/World/Drone", args_cli.height // 3, args_cli.width // 3, FOCAL, renderer)
        sim.reset()
        if lariad:
            lib = Library([m for models, _ in TREES.values() for m in models] + [ROCK, BUSH, BLUEBERRY, GRASS])
            all_trees, all_rocks = surround_items(trees, half, RING), surround_items(rocks, half, RING)
            add_trees(lib, all_trees)
            add_rocks(lib, verts, all_rocks)
            path_xy = rp["ugv_pos"][::5].reshape(-1, 3)[:, :2]
            start_xy = rp["ugv_pos"][0, :, :2].mean(0)
            edge = np.full(2, half + RING)
            add_vegetation(lib, height, -edge, edge, all_trees, all_rocks, path_xy, start_xy)
        else:
            lib = Library([])
            add_trees(lib, surround_items(trees, half, RING))
            add_rocks(lib, verts, rocks)

        flames = None
        if not args_cli.no_flow:
            try:
                flames = Flames(args_cli.flame_slots)
            except Exception as exc:
                print(f"[RENDER] Flow flames unavailable, keeping glowing fire cells: {exc!r}")
        lights = FireLights(8)
        flame_map = rp["flame"] if "flame" in rp.files else None
        names = [f"UAV {i}" for i in range(uav_pos.shape[1])] + [f"AMR {i}" for i in range(rp["ugv_pos"].shape[1])]
        colors = [UAV_COLOR] * uav_pos.shape[1] + [UGV_COLOR] * rp["ugv_pos"].shape[1]

        uav_order = [list(rp["uav_joint_names"]).index(k) for k in uavs[0].joint_names]
        ugv_order = [list(rp["ugv_joint_names"]).index(k) for k in ugvs[0].joint_names]
        points = fire.GetPointsAttr()
        team = rp["ugv_pos"][0]
        target, dist = team.mean(axis=0), 14.0
        frames = len(uav_pos)
        frame_dir = os.path.splitext(args_cli.out)[0] + "_frames"
        os.makedirs(frame_dir, exist_ok=True)
        print(f"[RENDER] quality {args_cli.quality}, {args_cli.spp} spp x {args_cli.subframes + 1} renders per frame")

        for t in range(-30, frames):
            k = max(t, 0)
            for i, uav in enumerate(uavs):
                place(uav, uav_pos[k, i], uav_quat[k, i], uav_joint[k, i], uav_order)
            for i, ugv in enumerate(ugvs):
                place(ugv, rp["ugv_pos"][k, i], rp["ugv_quat"][k, i], rp["ugv_joint"][k, i], ugv_order)
            heat = rp["fire"][k].reshape(-1).astype(np.float32)
            flame = (flame_map[k].reshape(-1).astype(np.float32) if flame_map is not None
                     else np.where(heat > HOT, 1.5 * heat, 0.0))
            points.Set(Vt.Vec3fArray.FromNumpy(fire_points(corners, centers, fire_base, heat,
                                                           0.15 if flames else 1.2)))
            burning = np.nonzero(heat > HOT)[0]
            if flames:
                pick = burning[spread_pick(centers[burning], flame[burning] + heat[burning], args_cli.flame_slots, 1.2)]
                flames.update(centers[pick], fire_base[pick], flame[pick])
            zones = fire_zones(heat.reshape(n, n), rp["fire_centers"], HOT)
            zones = sorted(zones, key=lambda z: -z[1].sum())[:8]
            lights.update([z[2] for z in zones], height(np.array([z[2] for z in zones]).reshape(-1, 2)),
                          [min(z[1].sum() / 6.0, 1.5) for z in zones])

            team = rp["ugv_pos"][k]
            spread = np.linalg.norm(team[:, :2] - team[:, :2].mean(axis=0), axis=1).max()
            target = 0.93 * target + 0.07 * team.mean(axis=0)
            target[:2] = np.clip(target[:2], -half + 4.0, half - 4.0)
            dist = 0.95 * dist + 0.05 * np.clip(1.8 * spread + 9.0, 14.0, 26.0)
            look = np.array([target[0], target[1], target[2] + 0.1])
            eye = look + dist * VIEW
            aim(camera, eye, look, sim.device)
            drone = uav_pos[k, 0]
            aim(drone_cam, drone + 0.9 * DRONE_VIEW, drone - np.array([0.0, 0.0, 0.15]), sim.device)

            sim.step()
            for _ in range(args_cli.subframes):
                sim.render()
            camera.update(dt=dt)
            drone_cam.update(dt=dt)
            if t < 0:
                continue
            frame = compose(camera.data.output["rgb"].torch[0, ..., :3], drone_cam.data.output["rgb"].torch[0, ..., :3])
            img = Image.fromarray(frame.cpu().numpy().astype(np.uint8))
            nodes = np.concatenate([uav_pos[k], rp["ugv_pos"][k] + np.array([0.0, 0.0, 0.1])])
            pix, ok = project(eye, look, nodes, args_cli.width, args_cli.height)
            draw_signals(img, pix, ok, names, colors, (t * dt) % 1.0)
            legend(img)
            img.save(os.path.join(frame_dir, f"{t:05d}.png"))
            if t % 100 == 0:
                print(f"[RENDER] frame {t}/{frames}")

        print(f"[RENDER] {frames} frames saved to {frame_dir}")


if __name__ == "__main__":
    main()
