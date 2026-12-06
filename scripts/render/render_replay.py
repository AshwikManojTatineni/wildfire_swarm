import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Render a recorded swarm replay with an RTX camera.")
parser.add_argument("--replay", type=str, default="logs/replay/replay.npz")
parser.add_argument("--out", type=str, default="logs/replay/swarm.mp4")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--subframes", type=int, default=4, help="Extra renders per frame to settle RTX noise.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sensors.camera.utils import save_images_to_file
from isaaclab.utils import instantiate
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

HOT = 0.1
VIEW = np.array([-0.45, -0.45, 0.77])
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
VEG_DENSITY, GRASS_DENSITY = 10.0, 10.0
CLUSTER_CHANCE, CLUSTER_SIZE, CLUSTER_RADIUS = 0.3, (5, 15), 0.15
VEG_XY, VEG_Z = (0.7, 1.1), (0.8, 1.0)
CLEARING = 6.0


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


def components(faces, n_verts):
    label = np.arange(n_verts)
    while True:
        new = label.copy()
        np.minimum.at(new, faces.reshape(-1), np.repeat(label[faces].min(axis=1), 3))
        new = new[new]
        if (new == label).all():
            return label[faces[:, 0]]
        label = new


def split_scene(verts, faces):
    face_label = components(faces, len(verts))
    ids, counts = np.unique(face_label, return_counts=True)
    ground_id = ids[counts.argmax()]
    trees, rocks = [], []
    for c in ids:
        if c == ground_id:
            continue
        f = faces[face_label == c]
        v = verts[np.unique(f)]
        z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
        if z1 - z0 > 2.0:
            xy = v[:, :2].mean(axis=0)
            r = float(np.linalg.norm(v[:, :2] - xy, axis=1).max())
            h = z1 - z0 - 0.2
            species = min(TREES, key=lambda k: abs(r / h - TREES[k][1]))
            trees.append((species, xy, z0 + 0.2, h, r))
        else:
            xy = v[:, :2].mean(axis=0)
            rocks.append((f, xy, z0, float(np.linalg.norm(v[:, :2] - xy, axis=1).max())))
    return faces[face_label == ground_id], trees, rocks


def ground_lookup(verts, ground_faces):
    g = verts[np.unique(ground_faces)]
    xs = np.unique(np.round(g[:, 0], 4))
    step = float(np.diff(xs).min())
    lo = g[:, :2].min(axis=0)
    idx = np.round((g[:, :2] - lo) / step).astype(int)
    grid = np.zeros(idx.max(axis=0) + 1)
    grid[idx[:, 0], idx[:, 1]] = g[:, 2]

    def height(xy):
        k = np.clip(np.round((xy - lo) / step).astype(int), 0, np.array(grid.shape) - 1)
        return grid[k[:, 0], k[:, 1]]

    return height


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


def add_vegetation(lib, height, lo, hi, trees, rocks, path_xy):
    rng = np.random.default_rng(2)
    area = float(np.prod(hi - lo))
    blocked = np.array([[t[1][0], t[1][1], t[4]] for t in trees] + [[r[1][0], r[1][1], r[3]] for r in rocks]
                       + [[p[0], p[1], 0.3] for p in path_xy] + [[0.0, 0.0, CLEARING]]).reshape(-1, 3)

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


def fire_points(corners, centers, base, heat):
    h = np.where(heat > HOT, 0.3 + 1.2 * heat, 0.0)[:, None, None]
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
        add_mesh("/World/Ground", verts, ground, diffuse_color=(0.24, 0.28, 0.13), roughness=1.0)
        height = ground_lookup(verts, ground)
        if lariad:
            sim_utils.bind_visual_material("/World/Ground", ground_material("/World/GroundMaterial"))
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
        uav_pos, uav_quat, uav_joint = (rp[n] if rp[n].ndim == 3 else rp[n][:, None]
                                        for n in ("uav_pos", "uav_quat", "uav_joint"))
        uavs = [Articulation(CRAZYFLIE_CFG.replace(prim_path=f"/World/UAV_{i}", spawn=cf2x))
                for i in range(uav_pos.shape[1])]
        jetbot = ArticulationCfg(
            spawn=sim_utils.UsdFileCfg(usd_path=f"{robots}/NVIDIA/Jetbot/jetbot.usd", activate_contact_sensors=False),
            actuators={"wheels": ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint"], stiffness=0.0, damping=None)},
        )
        ugvs = [Articulation(jetbot.replace(prim_path=f"/World/UGV_{i}")) for i in range(rp["ugv_pos"].shape[1])]

        renderer = IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(
            antialiasing_mode="TAA", enable_dl_denoiser=False, samples_per_pixel=12,
            enable_ambient_occlusion=True, enable_global_illumination=True,
        ))
        camera = make_camera("/World/Main", args_cli.height, args_cli.width, 24.0, renderer)
        drone_cam = make_camera("/World/Drone", args_cli.height // 3, args_cli.width // 3, 24.0, renderer)
        sim.reset()
        if lariad:
            lib = Library([m for models, _ in TREES.values() for m in models] + [ROCK, BUSH, BLUEBERRY, GRASS])
            add_trees(lib, trees)
            add_rocks(lib, verts, rocks)
            g = verts[np.unique(ground)][:, :2]
            path_xy = rp["ugv_pos"][::5].reshape(-1, 3)[:, :2]
            add_vegetation(lib, height, g.min(axis=0), g.max(axis=0), trees, rocks, path_xy)
        else:
            lib = Library([])
            add_trees(lib, trees)
            add_rocks(lib, verts, rocks)

        uav_order = [list(rp["uav_joint_names"]).index(n) for n in uavs[0].joint_names]
        ugv_order = [list(rp["ugv_joint_names"]).index(n) for n in ugvs[0].joint_names]
        points = fire.GetPointsAttr()
        team = rp["ugv_pos"][0]
        target, dist = team.mean(axis=0), 16.0
        frames = len(uav_pos)
        frame_dir = os.path.splitext(args_cli.out)[0] + "_frames"
        os.makedirs(frame_dir, exist_ok=True)

        for t in range(-30, frames):
            k = max(t, 0)
            for i, uav in enumerate(uavs):
                place(uav, uav_pos[k, i], uav_quat[k, i], uav_joint[k, i], uav_order)
            for i, ugv in enumerate(ugvs):
                place(ugv, rp["ugv_pos"][k, i], rp["ugv_quat"][k, i], rp["ugv_joint"][k, i], ugv_order)
            heat = rp["fire"][k].reshape(-1).astype(np.float32)
            points.Set(Vt.Vec3fArray.FromNumpy(fire_points(corners, centers, fire_base, heat)))

            team = rp["ugv_pos"][k]
            spread = np.linalg.norm(team[:, :2] - team[:, :2].mean(axis=0), axis=1).max()
            target = 0.93 * target + 0.07 * team.mean(axis=0)
            dist = 0.95 * dist + 0.05 * np.clip(2.2 * spread + 10.0, 16.0, 45.0)
            look = np.array([target[0], target[1], target[2] + 0.1])
            aim(camera, look + dist * VIEW, look, sim.device)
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
            save_images_to_file(frame[None].float() / 255.0, os.path.join(frame_dir, f"{t:05d}.png"))
            if t % 100 == 0:
                print(f"[RENDER] frame {t}/{frames}")

        print(f"[RENDER] {frames} frames saved to {frame_dir}")


if __name__ == "__main__":
    main()
