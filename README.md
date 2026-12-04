# Narrow Corridor High Speed Robot: wildfire swarm in Isaac Lab

One thermal UAV and four ground robots work as a team in a generated forest. The UAV searches for
hotspots and the ground robots drive to them, stop, and suppress the fire. All five agents are
trained together with multi-agent PPO (MAPPO, skrl) in Isaac Lab 2.3.2 (Isaac Sim 5.1.0), using
thousands of parallel forests on one GPU.

The task runs headless with physics only, so no RTX rendering is needed and it works on any Torch
GPU (A100, H100, H200, L40S). The sensors are Warp ray-casters against the forest mesh. Instead of a
camera, the video is a top-down view drawn from the logged simulation state.

The cluster workflow follows the ROB6323 Go2 project: `install.sh`/`install.slurm` pull the container
once, and `train.sh`/`train.slurm` train the policy and then record a video.

## Repository structure

```
wildfire_swarm/
├── install.sh / install.slurm        # CPU job: pull the Isaac Lab 2.3.2 container into /scratch
├── train.sh / train.slurm            # 1-GPU job: smoke test, or MAPPO training + rollout video
├── scripts/skrl/
│   ├── train.py                      # Isaac Lab's skrl trainer (+ this project's task import)
│   └── play.py                       # rollout (trained or random) + top-down video
├── source/narrow_corridor_robot/
│   └── narrow_corridor_robot/tasks/direct/swarm/
│       ├── swarm_env_cfg.py          # scene, sensors, rates, rewards
│       ├── swarm_env.py              # multi-agent env: control, sensing, fire, rewards, resets
│       ├── forest.py                 # forest terrain tile (ground + trunks, one mesh)
│       ├── fire.py                   # fire spread / suppression grid, one per env, on the GPU
│       ├── mission.py                # LiDAR ranges, thermal readings, shared map
│       ├── topdown.py                # top-down video frames
│       └── agents/                   # skrl MAPPO / IPPO configs
├── tests/                            # local unit tests (no simulator needed)
└── tutorial/tutorial.md              # step-by-step Torch walkthrough
```

## The task

| | UAV (`uav`) | Ground robots (`ugv_0..3`) |
| --- | --- | --- |
| Body | 0.3 m sphere, gravity off, altitude hold at 10 m | 0.35 m x 0.4 m cylinder, 30 kg |
| Action (2) | horizontal velocity, up to 4 m/s | forward speed up to 2 m/s, yaw rate up to 1.5 rad/s |
| Sensor | 5 x 5 downward thermal rays over 12 x 12 m (trunks block the view) | 36-ray 2D LiDAR, 10 m range |
| Observation | position, velocity, 25 thermal readings, 8 x 8 shared map | position, velocity, heading, 36 ranges, 8 x 8 shared map |

- **Forest:** each environment sits on a 40 x 40 m tile with a 6 m clearing in the middle and
  0.01-0.04 trees/m² around it. There are 64 different tiles.
- **Fire:** a 1 m grid per environment. Two cells ignite at least 9 m from the centre, and fire
  spreads to neighbouring cells once per second.
- **Shared map:** the UAV's thermal readings and what the ground robots see within 3 m.
- **Suppression:** a ground robot moving slower than 0.3 m/s reduces fire within 3 m by 0.5
  intensity per second.
- **Team reward:** fire suppressed, new hotspots found, getting closer to known hotspots,
  collisions, time, and a bonus when the fire is out.
- **Episode end:** the fire is out, or a robot leaves its tile or flips, or 90 s pass.
- **Rates:** physics runs at 240 Hz, policy decisions at 10 Hz, and the sensors update at 10 Hz.

## Quick start on Torch

```bash
ssh at6287@login.torch.hpc.nyu.edu
cd ~ && git clone https://github.com/AshwikManojTatineni/wildfire_swarm.git && cd wildfire_swarm
./install.sh          # once: pulls the container to /scratch/$USER/ncr_work (CPU job)
./train.sh smoke      # ~10 min: random actions, checks everything loads, writes a video
./train.sh            # MAPPO training (2 h cap), then a video of the trained policy
```

Videos are written to `logs/skrl/ncr_swarm/<run>/videos/play/topdown.mp4`. Copy one to your laptop with:

```bash
scp at6287@login.torch.hpc.nyu.edu:wildfire_swarm/logs/skrl/ncr_swarm/<run>/videos/play/topdown.mp4 .
```

The full walkthrough is in [tutorial/tutorial.md](tutorial/tutorial.md).

## Cluster resources

| Job | Request |
| --- | --- |
| `install.sh` | CPU only: 10 cores, 20 GB RAM, 2 h cap |
| `train.sh` | 1 GPU (`--gres=gpu:1`, any type), 10 cores, 20 GB RAM, 2 h cap |

Both jobs use account `torch_pr_742_tandon_advanced`. Training uses 4096 parallel environments (the smoke test 2048), enough to keep the GPU busy: Torch cancels GPU jobs below 50-60 % utilization.
Change that with `./train.sh train --num_envs 8192`. Extra arguments go straight to `train.py`.

## Local tests

```bash
python -m pytest -q      # forest, fire, sensing/map and video code; needs numpy, torch, trimesh, pillow, imageio
```
