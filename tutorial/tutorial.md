# Tutorial: running the wildfire swarm on Torch

As in the Go2 project, there are two jobs:

- **Install** (`./install.sh`): a CPU-only job that pulls the Isaac Lab 2.3.2 container once.
- **Train** (`./train.sh`): a one-GPU job that trains the swarm with MAPPO and then records a video
  of the trained policy. `./train.sh smoke` skips training and records random actions, which is a
  quick check that everything loads.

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

## 1. Install (CPU only, about 20-40 min)

```bash
./install.sh
squeue --me                        # PD = queued, R = running
tail -F logs/install_<id>.out
```

`install.sh` creates `logs/` and submits `install.slurm` (job name `ncr_at6287`, e-mail to
`at6287@nyu.edu`). On a CPU node, the job pulls `nvcr.io/nvidia/isaac-lab:2.3.2` into
`/scratch/$USER/ncr_work/isaac-lab_2.3.2.sif`. If the image is already there, the job skips the pull
and finishes in seconds. The last line of the log lists the `.sif` file and its size (about 15-20 GB).

## 2. Smoke test (one GPU, about 10 min)

```bash
./train.sh smoke
tail -F logs/train_<id>.out
```

This job:

1. prints the GPU it got (`nvidia-smi`);
2. installs the project package inside the container;
3. builds 2048 forests (enough work to keep the GPU busy);
4. runs 600 steps (60 s of simulated time) with random actions;
5. writes the top-down video.

The video is drawn from logged positions and the fire grid, so the job never needs the RTX renderer.
That is why any Torch GPU works, including A100, H100 and H200, which have no RT cores.

**Pass:** the job ends `COMPLETED`, and `logs/train_<id>.out` contains
`[INFO] top-down video: .../topdown.mp4 (600 frames)` followed by the path under `Videos:`.
In the video you should see:

- trunks as dark dots;
- two red fire cells that grow and spread;
- the orange UAV;
- four white ground robots with heading lines, moving randomly.

## 3. Train (one GPU, 2 h cap)

```bash
./train.sh                                        # 4096 environments, MAPPO
./train.sh train --num_envs 8192 --max_iterations 2000   # extra args go to train.py
```

skrl writes TensorBoard logs and checkpoints to `logs/skrl/ncr_swarm/<date>_mappo_torch/`. After
training, the same job loads the newest checkpoint, runs 600 steps with 2048 environments and saves
`logs/skrl/ncr_swarm/<run>/videos/play/topdown.mp4`.

If training hits the 2 h cap (`sacct` shows `TIMEOUT`), the checkpoints written so far are kept.
Lower `--max_iterations`, or watch the reward curve first:

```bash
# on a Torch compute or OnDemand session with the container, or after copying logs/ to your laptop
tensorboard --logdir logs/skrl/ncr_swarm
```

## 4. Getting the video

Run on your laptop (same login host as `ssh`):

```bash
scp at6287@login.torch.hpc.nyu.edu:wildfire_swarm/logs/skrl/ncr_swarm/<run>/videos/play/topdown.mp4 .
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
