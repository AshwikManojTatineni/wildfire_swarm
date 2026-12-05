import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Render a few RTX camera frames and save one image.")
parser.add_argument("--frames", type=int, default=30)
parser.add_argument("--out", type=str, default="logs/rtx_probe")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sensors.camera.utils import save_images_to_file
from isaaclab.utils import instantiate
from isaaclab_physx.renderers import IsaacRtxRendererCfg


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/ground", ground)
        light = sim_utils.DistantLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)
        cube = sim_utils.CuboidCfg(size=(0.5, 0.5, 0.5), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.3, 0.0)))
        cube.func("/World/Cube", cube, translation=(0.0, 0.0, 0.25))
        sim_utils.create_prim("/World/Origin", "Xform")
        camera = instantiate(CameraCfg(
            prim_path="/World/Origin/Camera",
            update_period=0,
            height=360,
            width=640,
            data_types=["rgb"],
            renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 1.0e4)),
        ))
        sim.reset()
        camera.set_world_poses_from_view(
            torch.tensor([[2.5, 2.5, 2.0]], device=sim.device), torch.tensor([[0.0, 0.0, 0.25]], device=sim.device)
        )
        for _ in range(args_cli.frames):
            sim.step()
            camera.update(dt=sim.get_physics_dt())
        rgb = camera.data.output["rgb"].torch
        os.makedirs(args_cli.out, exist_ok=True)
        save_images_to_file(rgb[:1].float() / 255.0, os.path.join(args_cli.out, "frame.png"))
        print(f"[RTX_PROBE] rgb shape={tuple(rgb.shape)} mean={rgb.float().mean().item():.1f} "
              f"saved={os.path.join(args_cli.out, 'frame.png')}")


if __name__ == "__main__":
    main()
