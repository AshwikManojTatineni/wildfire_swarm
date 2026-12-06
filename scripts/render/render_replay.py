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
TREES = {"birch": ("Gray_Birch.usd", 0.020), "spruce": ("Norway_Spruce.usd", 0.035), "pine": ("Douglas_Fir.usd", 0.028)}
VEGETATION = os.environ.get(
    "NCR_VEGETATION_ROOT", "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees")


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
    trees, rock_faces = [], []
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
            rock_faces.append(f)
    rocks = np.concatenate(rock_faces) if rock_faces else np.zeros((0, 3), dtype=faces.dtype)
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


def world_height(path):
    from pxr import Usd, UsdGeom

    prim = sim_utils.get_current_stage().GetPrimAtPath(path)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
    return 0.0 if box.IsEmpty() else float(box.GetSize()[2])


def add_trees(trees):
    rng = np.random.default_rng(0)
    bark = sim_utils.PreviewSurfaceCfg(diffuse_color=BARK, roughness=0.9)
    unit = {}
    for i, (species, xy, base, h, r) in enumerate(trees):
        name = TREES[species][0]
        path, yaw = f"/World/Trees/Tree_{i}", rng.uniform(0, 2 * np.pi)
        try:
            tree = sim_utils.UsdFileCfg(usd_path=f"{VEGETATION}/{name}")
            tree.func(path, tree, translation=(float(xy[0]), float(xy[1]), base), orientation=yaw_xyzw(yaw))
            if species not in unit:
                unit[species] = world_height(path)
                print(f"[RENDER] {name}: {unit[species]:.2f} m tall as loaded")
            if unit[species] < 1e-3:
                raise RuntimeError("model has no geometry")
            scale = sim_utils.get_current_stage().GetPrimAtPath(path).GetAttribute("xformOp:scale")
            scale.Set(scale.Get() * (h / unit[species]))
        except Exception as err:
            sim_utils.get_current_stage().RemovePrim(path)
            print(f"[RENDER] tree model {name} unavailable ({err}); drawing a simple tree")
            trunk = sim_utils.CylinderCfg(radius=r, height=h, axis="Z", visual_material=bark)
            trunk.func(f"{path}_trunk", trunk, translation=(float(xy[0]), float(xy[1]), base + h / 2))
            crown = sim_utils.ConeCfg(radius=1.0 + 2.0 * r, height=3.5, axis="Z",
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=LEAVES, roughness=0.8))
            crown.func(f"{path}_crown", crown, translation=(float(xy[0]), float(xy[1]), base + h - 0.3))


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
        print(f"[RENDER] scene: {len(trees)} trees, {len(rocks)} rock faces, tree models from {VEGETATION}")
        add_mesh("/World/Ground", verts, ground, diffuse_color=(0.24, 0.28, 0.13), roughness=1.0)
        if len(rocks):
            add_mesh("/World/Rocks", verts, rocks, diffuse_color=(0.33, 0.32, 0.30), roughness=0.95)
        add_trees(trees)
        centers = rp["fire_centers"].reshape(-1, 2)
        fire_base = ground_lookup(verts, ground)(centers)
        corners, fire_faces = fire_boxes(len(centers))
        heat = rp["fire"][0].reshape(-1).astype(np.float32)
        fire = add_mesh("/World/Fire", fire_points(corners, centers, fire_base, heat), fire_faces,
                        diffuse_color=(1.0, 0.25, 0.0), emissive_color=(1.0, 0.35, 0.0))
        sky = sim_utils.DomeLightCfg(intensity=900.0, color=(0.7, 0.8, 1.0))
        sky.func("/World/Sky", sky)
        sun = sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 0.93, 0.8), angle=1.0)
        sun.func("/World/Sun", sun, orientation=(0.35, 0.2, 0.0, 0.91))

        cf2x = CRAZYFLIE_CFG.spawn.replace(usd_path=f"{robots}/Bitcraze/Crazyflie/cf2x.usd")
        uav = Articulation(CRAZYFLIE_CFG.replace(prim_path="/World/UAV", spawn=cf2x))
        jetbot = ArticulationCfg(
            spawn=sim_utils.UsdFileCfg(usd_path=f"{robots}/NVIDIA/Jetbot/jetbot.usd", activate_contact_sensors=False),
            actuators={"wheels": ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint"], stiffness=0.0, damping=None)},
        )
        ugvs = [Articulation(jetbot.replace(prim_path=f"/World/UGV_{i}")) for i in range(rp["ugv_pos"].shape[1])]

        renderer = IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(
            antialiasing_mode="TAA", enable_dl_denoiser=False, samples_per_pixel=4,
            enable_ambient_occlusion=True, enable_global_illumination=True,
        ))
        camera = make_camera("/World/Main", args_cli.height, args_cli.width, 24.0, renderer)
        drone_cam = make_camera("/World/Drone", args_cli.height // 3, args_cli.width // 3, 24.0, renderer)
        sim.reset()

        uav_order = [list(rp["uav_joint_names"]).index(n) for n in uav.joint_names]
        ugv_order = [list(rp["ugv_joint_names"]).index(n) for n in ugvs[0].joint_names]
        points = fire.GetPointsAttr()
        team = rp["ugv_pos"][0]
        target, dist = team.mean(axis=0), 16.0
        frames = len(rp["uav_pos"])
        frame_dir = os.path.splitext(args_cli.out)[0] + "_frames"
        os.makedirs(frame_dir, exist_ok=True)

        for t in range(-30, frames):
            k = max(t, 0)
            place(uav, rp["uav_pos"][k], rp["uav_quat"][k], rp["uav_joint"][k], uav_order)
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
            drone = rp["uav_pos"][k]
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
