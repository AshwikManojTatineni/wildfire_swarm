# Tutorial: running the wildfire swarm on Torch

As in the Go2 project, there are two jobs:

- **Install** (`./install.sh`): a CPU-only job. It pulls the Isaac Lab 2.3.2 container and
  downloads the Crazyflie and Nova Carter robot models once.
- **Train** (`./train.sh`): three chained jobs. MAPPO training on one GPU, then the comparison with
  the classical planners plus a recording of the policy, then the path-traced video on an L40S. All
  results land in one folder, `logs/results/<date>/`.
  - `./train.sh smoke` runs random actions instead, a quick check that everything loads.
  - `./train.sh train` trains only; `./train.sh video` records and renders the newest checkpoint.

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
asset server into `/scratch/$USER/ncr_work/assets`: the Nova Carter (with every file it references), the Crazyflie, and one configuration
file each. It also checks out the asset folder of the LARIAD Offroad-Nav terrain generator (about
0.9 GB: trees, bushes, grass, rock, ground textures and sky) into `/scratch/$USER/ncr_work/assets/lariad`,
used only for the video. GPU jobs read the models from there, so they need no internet access. Anything already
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
3. builds 1024 dense forests, each with three Crazyflies and four Nova Carters;
4. runs 600 steps (60 s of simulated time) with random actions.

It runs headless without rendering, so any Torch GPU works.

**Pass:** the job ends `COMPLETED` with no Python traceback in `logs/train_<id>.err`. A message
such as `Robot models missing` means `./install.sh` has to run first.

## 2b. Look at the terrain before training (optional, about 30-45 min)

```bash
./train.sh preview
./train.sh preview --replay_env 5 --seed 7       # another forest
```

This is `./train.sh video` without a policy. The robots take random actions for 30 s in 16 forests,
forest 0 (or `--replay_env`) is saved to `logs/results/<date>_preview/replay.npz`, and the L40S job
renders it with LARIAD's assets to `swarm.mp4` in the same folder; the live map is drawn to `map.mp4`.
Use it to check the hills, trees, rocks and vegetation; the robots will just wander.

To see all 64 forest tiles that training uses at once, without a GPU, run on any machine with numpy,
trimesh and matplotlib:

```bash
python scripts/terrain_atlas.py            # writes logs/terrain_atlas.png
python scripts/terrain_atlas.py --seed 7   # the tiles a run with --seed 7 would use
```

It rebuilds the tiles with the same code and seed as training and draws each one from above: shaded
hills with 0.5 m contours, trees by species, rocks, and the start clearing. Each column of the sheet
holds one eighth of the environments, spread over its eight rows.

## 3. Train (one GPU, 2 h cap)

```bash
./train.sh                                        # train -> compare and record -> render
./train.sh all --num_envs 8192 --max_iterations 2000     # extra args go to train.py
./train.sh train                                  # training only
```

skrl writes TensorBoard logs and checkpoints to `logs/skrl/ncr_swarm/<date>_mappo_torch/`.
Training stops on its own once the mean episode return has not improved by 2 % over 6 checks
(one episode, 600 steps, apart; at least 12000 steps), or after 4.5 h; the log shows `[CONVERGENCE]` lines and `convergence.csv`
holds the curve. The evaluation job starts when training ends, even on a time-out, and uses the
newest checkpoint.

Checkpoints from before the consensus maps and smoke (observations grew by 6 values per robot) do not
load, so train again.

If training hits the 2 h cap (`sacct` shows `TIMEOUT`), the checkpoints written so far are kept.
Lower `--max_iterations`, or watch the reward curve first:

```bash
# on a Torch compute or OnDemand session with the container, or after copying logs/ to your laptop
tensorboard --logdir logs/skrl/ncr_swarm
```

## 3b. Compare with classical navigation (up to three 2 h GPU jobs)

Runs after training as part of `./train.sh` (the `evaluate` jobs). Each method is saved to
`comparison/runs/` as soon as it finishes, and a job starts no method it cannot finish within 95 min,
so a time-out never loses finished methods; the next job skips them. To run it again by hand:

```bash
./train.sh evaluate                                 # comparison and a 90 s policy recording (GPU)
./train.sh post logs/results/job_<id>               # its graphs and videos (CPU job)
./train.sh compare                                  # newest checkpoint, 512 forests, 90 s each
./train.sh compare --num_envs 64 --steps 600        # extra args go to scripts/eval/compare.py
./train.sh compare --checkpoint logs/skrl/ncr_swarm/<run>/checkpoints/best_agent.pt
```

The learned policy and every classical method run in turn on the same forests and the same fire
starts (same seed), and every method plans on the robots' own consensus maps. The team starts at the
west edge each time. Results go to the run folder (`logs/results/<date>/`, or `logs/results/job_<id>/`
when run by hand):

| Folder / file | Holds |
| --- | --- |
| `methods/<method>.mp4` | live map of forest 0 driven by that method (policy or classical) |
| `methods/all_methods.mp4` | all methods side by side, each with its spots reached and coverage |
| `convergence/` | the training run's `convergence.csv`, TensorBoard events and `convergence.png` |
| `comparison/` | the graphs below and `results.npz` |


| File | Shows |
| --- | --- |
| `time_vs_coverage.png` | area covered, fire spots reached, cells burning and cells burned, over time |
| `time_to_reach_all.png` | share of forests where every fire spot was reached / the fire was out by time t |
| `summary_bars.png` | time to reach all spots, time to contain, burned cells and collisions per method |
| `convergence.png` | the policy's training curves, with each classical method as a dashed reference line |
| `summary.md`, `summary.csv` | the same numbers as a table |

Forests where not every spot was reached count as the full 90 s. Without a checkpoint the job compares
only the classical methods.

## 4. Rendered video and live map video (record, render and a CPU job, each capped at 2 h)

The render step needs the Isaac Lab 3.0 container. Pull it once (the 2.3.2 image is kept):

```bash
./install.sh render
```

Then:

```bash
./train.sh video
```

This submits two jobs; the second starts only if the first succeeds:

1. **`record`** (any GPU, Isaac Lab 2.3.2): loads the newest checkpoint, runs 16 forests for 900 steps
   (90 s), and saves forest 0 to `logs/results/<date>_record/replay.npz`: the robots' positions and joints 30 times per
   second, the fire grid, the team's shared map and coverage, and the forest mesh. During the run a
   separate fire-service process receives the fire and robot positions and returns heat flux, a costmap,
   smoke and each robot's heat dose; these are saved too. The CPU job (`post.slurm`) then draws `map.mp4`, a
   top-down live map: true fire and burned forest, the fire the team has mapped, the heat-flux costmap,
   drifting smoke, the obstacles in the team map (UAV depth view + AMR LiDAR, white dots), the 16
   sections and which are reached, every robot as a node with the radio links that were up at that
   moment and its trail, and the fire zones as nodes. Each AMR shows a white ring where it thinks it is
   (its localization estimate) and, when it holds one, an A* path to the goal a drone sent it, labelled
   with the goal's coordinates (cost = distance x (1 + 5 x cost/100), as in Fire as a Service). For the
   classical methods each UAV has a yellow line to the area it is heading for: a stale hotspot, forest
   nobody has seen, or a point up a smoke plume; the learned policy has no explicit UAV target, so its UAVs have none.
2. **`render`** (L40S, Isaac Lab 3.0 / Isaac Sim 6.2): rebuilds that forest with the same Crazyflie and
   Nova Carter models, moves them through the recording, and renders a 1280 x 720 camera that looks down
   on the canopy, with a close-up of the first drone in the top-right corner. It uses RTX path tracing
   (16 samples per render, 5 renders accumulated per frame, OptiX denoiser), so the image is not grainy.
   The scene is dressed with LARIAD's assets: textured ground, sky, its birch and Douglas fir models at
   the trunk positions, its rock model, and a dense understory of bushes, blueberries and grass. Flames
   and smoke come from Omniverse Flow: up to 24 Flow emitters sit on the hottest burning cells, sized
   by the fire service's flame height, and orange lights light the trees around each fire zone. If the
   Flow extension or its fire preset is missing in the container, the log says so and burning cells show
   as glowing orange blocks instead. The robots are hidden under the canopy, so each one is drawn as a
   pulsing signal marker with its name (yellow: UAV, cyan: AMR). The tile is mirrored into a 12 m ring
   around it and the camera stays over the forest, so the frame never shows the empty space past the
   tile edge. The frames are encoded to mp4 at the end.

   Faster, lower-quality options: `--quality realtime` (RTX real-time mode with the DL denoiser) or a
   lower `--spp`, passed to the render step by editing the `render` line in `train.slurm`.

Isaac Sim 5.1, used for training, crashes while rendering on Torch's L40S driver; 6.2 does not. To pick
the checkpoint, pass it to the record step: `./train.sh video --checkpoint logs/skrl/ncr_swarm/<run>/checkpoints/agent_6000.pt`.
Each run builds 64 different forest tiles (hills, 15-25 trees and 1-3 rocks per 100 m²), and the 16 recorded
environments sit on different tiles. To film another forest, pick its environment (0-15) with
`--replay_env`; to get a new set of 64 forests, change `--seed`:
`./train.sh video --replay_env 5 --seed 7`.
To use another RT-core GPU: `RENDER_OPTS="--gres=gpu:<type>:1 --mem=32GB --time=02:00:00" ./train.sh video`.

To copy a run to your laptop (same login host as `ssh`):

```bash
scp -r at6287@login.torch.hpc.nyu.edu:wildfire_swarm/logs/results/<date> .
```

The `Videos:` lines at the end of `logs/train_<id>.out` give the exact path. You can also use
[Open OnDemand](https://services.rt.nyu.edu/docs/hpc/ood/ood_intro/): go to **Files → Home Directory →
wildfire_swarm/logs/results/<date>/**, then use **Download**. In VS Code Remote-SSH, right-click the
file and choose **Download…**.

`logs/` is git-ignored. Delete old runs when you no longer need them (`myquota` shows home usage).

## Where to look when something fails

| What | Where |
| --- | --- |
| Job output and errors | `logs/train_<id>.out`, `logs/train_<id>.err` |
| Job state and exit reason | `sacct -j <id> --format=JobID,State,ExitCode,Elapsed,MaxRSS,ReqTRES` |
| `Invalid account` | the project allocation is not active yet; check [projects.hpc.nyu.edu](https://projects.hpc.nyu.edu) |
| `No such file ... isaac-lab_2.3.2.sif` | run `./install.sh` first (or again, if scratch was purged) |
| `CANCELLED` with low GPU use, or an HPC warning email | Torch cancels GPU jobs under 50 % use; check `logs/gpu_<id>.csv`. Keep CPU work (plots, videos, encoding) in `post.slurm`, and raise `--num_envs` |
| Graphs or videos missing after a run | run the CPU job again: `./train.sh post logs/results/<date>` |
| Evaluate failed or timed out but training finished | `./train.sh resume logs/results/<date>` runs the methods still missing, then render and the CPU job; add `norender` to skip the L40S render |
| `Segmentation fault` within seconds of Isaac Sim starting (`appState = 'startup'`) | an occasional startup crash; every job now retries once when Isaac Sim dies in its first 3 min, and copies the crash trace to `logs/*.py.txt` |
| `Robot models missing` | run `./install.sh` (it downloads the Nova Carter and Crazyflie models) |
| `needs an RT-core GPU` | `render` landed on an A100/H100; set `RENDER_OPTS` to an RT-core partition |
| Rendered video turns grey part way through | Flow smoke building up over the scene; the render now scales smoke to 10 % (`--smoke 0.1` in `render_replay.py`, use `0` to turn it off) |
| No `swarm.mp4` after `render` | the frames are in `logs/results/<date>/swarm_frames/`; run `./train.sh encode logs/results/<date>` |
| Half the rendered frame is grey | the camera looked past the tile edge; fixed by the mirrored ring, re-run `./train.sh render` |
| Training stops at about 1700 steps with `best -inf` | the old convergence check never stored a best return; fixed, pull the latest code |
