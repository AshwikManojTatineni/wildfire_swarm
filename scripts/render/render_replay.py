import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Render a recorded swarm replay with an RTX camera.")
parser.add_argument("--replay", type=str, default="logs/replay/replay.npz")
parser.add_argument("--out", type=str, default="logs/replay/swarm.mp4")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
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

HOT = 0.1
EYE = (-8.0, -8.0, 6.0)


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


def fire_boxes(n):
    corners = np.array([[x, y, z] for z in (0, 1) for y in (-0.5, 0.5) for x in (-0.5, 0.5)], dtype=np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    faces = (tris[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return corners, faces


def fire_points(corners, centers, heat):
    h = np.where(heat > HOT, 0.3 + 1.2 * heat, 0.0)[:, None, None]
    size = np.where(heat > HOT, 0.9, 0.0)[:, None, None]
    pts = corners[None] * np.concatenate([size, size, h], axis=-1)
    pts[..., :2] += centers[:, None, :]
    return pts.reshape(-1, 3)


def xyzw(q):
    return q[..., [1, 2, 3, 0]]


def place(robot, pos, quat, joints, order):
    dev = robot.device
    pose = torch.tensor(np.concatenate([pos, xyzw(quat)])[None], dtype=torch.float32, device=dev)
    robot.write_root_pose_to_sim_index(root_pose=pose)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev))
    robot.write_joint_position_to_sim_index(position=torch.tensor(joints[order][None], dtype=torch.float32, device=dev))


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
        ground = (verts[faces][:, :, 2] < 0.01).all(axis=1)
        add_mesh("/World/Ground", verts, faces[ground], diffuse_color=(0.22, 0.32, 0.14), roughness=0.9)
        add_mesh("/World/Trunks", verts, faces[~ground], diffuse_color=(0.30, 0.20, 0.12), roughness=0.8)
        centers = rp["fire_centers"].reshape(-1, 2)
        corners, fire_faces = fire_boxes(len(centers))
        fire = add_mesh("/World/Fire", fire_points(corners, centers, rp["fire"][0].reshape(-1).astype(np.float32)),
                        fire_faces, diffuse_color=(1.0, 0.25, 0.0), emissive_color=(1.0, 0.35, 0.0))
        sky = sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.8, 0.9))
        sky.func("/World/Sky", sky)
        sun = sim_utils.DistantLightCfg(intensity=2500.0, color=(1.0, 0.95, 0.85), angle=1.0)
        sun.func("/World/Sun", sun, orientation=(0.35, 0.2, 0.0, 0.91))

        uav = Articulation(CRAZYFLIE_CFG.replace(
            prim_path="/World/UAV", spawn=CRAZYFLIE_CFG.spawn.replace(usd_path=f"{robots}/Bitcraze/Crazyflie/cf2x.usd")))
        jetbot = ArticulationCfg(
            spawn=sim_utils.UsdFileCfg(usd_path=f"{robots}/NVIDIA/Jetbot/jetbot.usd", activate_contact_sensors=False),
            actuators={"wheels": ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint"], stiffness=0.0, damping=None)},
        )
        ugvs = [Articulation(jetbot.replace(prim_path=f"/World/UGV_{i}")) for i in range(rp["ugv_pos"].shape[1])]

        sim_utils.create_prim("/World/CameraRig", "Xform")
        camera = instantiate(CameraCfg(
            prim_path="/World/CameraRig/Camera",
            update_period=0,
            height=args_cli.height,
            width=args_cli.width,
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.1, 1.0e3)),
        ))
        sim.reset()

        uav_order = [list(rp["uav_joint_names"]).index(n) for n in uav.joint_names]
        ugv_order = [list(rp["ugv_joint_names"]).index(n) for n in ugvs[0].joint_names]
        points = fire.GetPointsAttr()
        target = rp["ugv_pos"][0].mean(axis=0)
        frames = len(rp["uav_pos"])
        frame_dir = os.path.splitext(args_cli.out)[0] + "_frames"
        writer = video_writer(args_cli.out, round(1 / dt))
        if writer is None:
            os.makedirs(frame_dir, exist_ok=True)

        for t in range(-30, frames):
            k = max(t, 0)
            place(uav, rp["uav_pos"][k], rp["uav_quat"][k], rp["uav_joint"][k], uav_order)
            for i, ugv in enumerate(ugvs):
                place(ugv, rp["ugv_pos"][k, i], rp["ugv_quat"][k, i], rp["ugv_joint"][k, i], ugv_order)
            points.Set(Vt.Vec3fArray.FromNumpy(fire_points(corners, centers, rp["fire"][k].reshape(-1).astype(np.float32))))
            target = 0.95 * target + 0.05 * rp["ugv_pos"][k].mean(axis=0)
            look = torch.tensor([[target[0], target[1], 0.5]], dtype=torch.float32, device=sim.device)
            camera.set_world_poses_from_view(look + torch.tensor([EYE], device=sim.device), look)
            sim.step()
            camera.update(dt=dt)
            if t < 0:
                continue
            rgb = camera.data.output["rgb"].torch[0, ..., :3]
            if writer is not None:
                writer.append_data(rgb.cpu().numpy())
            else:
                save_images_to_file(rgb[None].float() / 255.0, os.path.join(frame_dir, f"{t:05d}.png"))
            if t % 100 == 0:
                print(f"[RENDER] frame {t}/{frames}")

        if writer is not None:
            writer.close()
            print(f"[RENDER] video saved: {args_cli.out}")
        else:
            print(f"[RENDER] no mp4 encoder in the image; PNG frames saved to {frame_dir}")


def video_writer(path, fps):
    try:
        import imageio.v2 as imageio

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    except Exception as err:
        print(f"[RENDER] mp4 writer unavailable ({err})")
        return None


if __name__ == "__main__":
    main()
