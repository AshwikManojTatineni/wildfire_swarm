# Tutorial: running the wildfire swarm on Torch

As in the Go2 project, there are two jobs:

- **Install** (`./install.sh`): a CPU-only job. It pulls the Isaac Lab 2.3.2 container and
  downloads the Crazyflie and Jetbot robot models once.
- **Train** (`./train.sh`): a one-GPU job that trains the swarm with MAPPO.
  - `./train.sh smoke` runs random actions instead, a quick check that everything loads.
  - `./train.sh play` records a rendered video of the trained policy.

## 0. Connect and clone (login node, light work only)

Connect with `ssh at6287@login.torch.hpc.nyu.edu`. Off campus, connect to the NYU VPN first; see the
[Torch connection guide](https://services.rt.nyu.edu/docs/hpc/connecting_to_hpc/connecting_to_hpc/).

```bash
cd ~
git clone https://github.com/AshwikManojTatineni/wildfire_swarm.git
cd wildfire_swarm
```

There is nothing to configure. Both jobs use the account `torch_pr_742_tandon_advanced`, set in the
`#SBATCH` headers of `install.slurm` and `train.slurm`. Code and results stay in `~/wildfire_swarm`.
The container image goes to `/scratch/$USER/ncr_work`, which is not backed up and is purged after
60 days without access. If it is purged, run `./install.sh` again.

## 1. Install (CPU only, about 20-40 min the first time)

```bash
./install.sh
squeue --me                        # PD = queued, R = running
tail -F logs/install_<id>.out
```

`install.sh` creates `logs/` and submits `install.slurm` (job name `ncr_at6287`, e-mail to
`at6287@nyu.edu`). On a CPU node, the job pulls `nvcr.io/nvidia/isaac-lab:2.3.2` into
`/scratch/$USER/ncr_work/isaac-lab_2.3.2.sif`. It then downloads four small USD files from NVIDIA's
asset server into `/scratch/$USER/ncr_work/assets`: the Jetbot, the Crazyflie, and one configuration
file each. GPU jobs read the models from there, so they need no internet access. Anything already
present is skipped, so if you installed before, run `./install.sh` again and it only adds the models.
The log ends by listing the `.sif` file (about 15-20 GB) and the four `.usd` files.

## 2. Smoke test (one GPU, about 10 min)

```bash
./train.sh smoke
tail -F logs/train_<id>.out
```

This job:

1. prints the GPU it got (`nvidia-smi`);
2. installs the project package inside the container;
3. builds 2048 forests, each with one Crazyflie and four Jetbots;
4. runs 600 steps (60 s of simulated time) with random actions.

It runs headless without rendering, so any Torch GPU works.

**Pass:** the job ends `COMPLETED` with no Python traceback in `logs/train_<id>.err`. A message
such as `Robot models missing` means `./install.sh` has to run first.

## 3. Train (one GPU, 2 h cap)

```bash
./train.sh                                        # 4096 environments, MAPPO
./train.sh train --num_envs 8192 --max_iterations 2000   # extra args go to train.py
```

skrl writes TensorBoard logs and checkpoints to `logs/skrl/ncr_swarm/<date>_mappo_torch/`.

If training hits the 2 h cap (`sacct` shows `TIMEOUT`), the checkpoints written so far are kept.
Lower `--max_iterations`, or watch the reward curve first:

```bash
# on a Torch compute or OnDemand session with the container, or after copying logs/ to your laptop
tensorboard --logdir logs/skrl/ncr_swarm
```

## 4. Rendered video (one RT-core GPU, under 30 min)

```bash
./train.sh play
```

This works like the Go2 project's `play.py --video`. The job loads the newest checkpoint and runs 16
forests. Isaac Lab's renderer records 600 steps (60 s) from a camera that follows `ugv_0` in forest 0.
Burning cells appear as glowing orange tiles.

Rendering needs RT cores, which A100, H100, H200 and B200 GPUs lack. `train.sh` therefore sends
`play` to `g2-standard-12`, the partition the Go2 project used. If your account cannot use that
partition, pick another RT-core GPU, for example:
`RENDER_OPTS="--constraint=l40s --mem=32GB --time=00:30:00" ./train.sh play`.
If the job lands on a GPU without RT cores, it stops with a message saying so.

To copy the video to your laptop (same login host as `ssh`):

```bash
scp at6287@login.torch.hpc.nyu.edu:wildfire_swarm/logs/skrl/ncr_swarm/<run>/videos/play/rl-video-step-0.mp4 .
```

The `Videos:` lines at the end of `logs/train_<id>.out` give the exact path. You can also use
[Open OnDemand](https://services.rt.nyu.edu/docs/hpc/ood/ood_intro/): go to **Files → Home Directory →
wildfire_swarm/logs/skrl/ncr_swarm/**, then use **Download**. In VS Code Remote-SSH, right-click the
file and choose **Download…**.

`logs/` is git-ignored. Delete old runs when you no longer need them (`myquota` shows home usage).

## Where to look when something fails

| What | Where |
| --- | --- |
| Job output and errors | `logs/train_<id>.out`, `logs/train_<id>.err` |
| Job state and exit reason | `sacct -j <id> --format=JobID,State,ExitCode,Elapsed,MaxRSS,ReqTRES` |
| `Invalid account` | the project allocation is not active yet; check [projects.hpc.nyu.edu](https://projects.hpc.nyu.edu) |
| `No such file ... isaac-lab_2.3.2.sif` | run `./install.sh` first (or again, if scratch was purged) |
| `CANCELLED` with low GPU use | Torch cancels jobs that leave the GPU idle; increase `--num_envs` |
| `Robot models missing` | run `./install.sh` (it downloads the Jetbot and Crazyflie models) |
| `needs an RT-core GPU` | `play` landed on an A100/H100; set `RENDER_OPTS` to an RT-core partition |
