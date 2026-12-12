# Narrow Corridor High Speed Robot: wildfire swarm in Isaac Lab

Three thermal UAVs and four Nova Carter ground robots work as a team in a dense generated forest. Fire zones
ignite at random places around the forest. The UAVs search for hotspots and the ground robots drive
to them, stop, and suppress the fire, while the team spreads out to reach every section of the forest
and keeps the burned area small. All seven agents are
trained together with multi-agent PPO (MAPPO, skrl) in Isaac Lab 2.3.2 (Isaac Sim 5.1.0), using
thousands of parallel forests on one GPU.

The robots are NVIDIA's own models, loaded the same way the ROB6323 Go2 project loads
`UNITREE_GO2_CFG`. The UAV is the Crazyflie quadrotor (`CRAZYFLIE_CFG` from `isaaclab_assets`). The
ground robots are Nova Carters, NVIDIA's 0.73 x 0.83 m differential-drive AMR from the Isaac Sim asset
library, driven by wheel-speed targets (0.14 m wheels, 0.413 m track). The sensors are Warp ray-casters against the forest mesh.

The cluster workflow also follows the Go2 project:
- `install.sh`/`install.slurm` pull the container and download the robot models once.
- `train.sh`/`train.slurm` train headless on any GPU.
- `./train.sh video` makes a rendered video in two chained jobs. First the trained policy runs in
  Isaac Lab 2.3.2 and forest 0 is recorded, with a separate fire-service process computing heat
  flux, smoke and robot heat dose; this step also draws the live map video. Then Isaac Lab 3.0
  (Isaac Sim 6.2) replays the recording with the same robot models and renders it with path-traced
  RTX and Omniverse Flow flames on an L40S.

## Repository structure

```
wildfire_swarm/
├── install.sh / install.slurm        # CPU job: container + robot models into /scratch
├── train.sh / train.slurm            # 1-GPU job: smoke test, MAPPO training, or rendered video
├── scripts/skrl/
│   ├── train.py                      # Isaac Lab's skrl trainer (+ this project's task import)
│   └── play.py                       # rollout (trained or random), optional --record replay.npz
├── scripts/eval/
│   ├── compare.py                    # learned policy vs classical navigation, same forests and fires
│   ├── method_videos.py              # one map video per method, plus a side-by-side mosaic
│   ├── plots.py                      # graphs: time vs coverage, spots reached, time to reach all, convergence
│   └── kinematic_sim.py              # small 2D stand-in for the simulator, for local checks only
├── scripts/pegasus/swarm_pegasus.py # Isaac Sim 6.2 + Pegasus runner
├── pegasus.slurm                 # GPU job for the Pegasus runner
├── scripts/fire_service.py           # fire service process: heat flux, costmap, smoke, robot heat dose
├── scripts/render/
│   ├── render_replay.py              # Isaac Lab 3.0: rebuild forest 0, path-traced video with Flow flames
│   ├── map_video.py                  # live map video: fire spread, costmap, coverage, robot nodes, A* plans
│   ├── scene.py                      # shared helpers: split the forest mesh, ground height, fire zones
│   └── rtx_probe.py                  # Isaac Lab 3.0: one RTX camera frame, checks rendering works
├── source/narrow_corridor_robot/
│   └── narrow_corridor_robot/tasks/direct/swarm/
│       ├── swarm_env_cfg.py          # scene, sensors, rates, rewards
│       ├── swarm_params.py           # constants and mission parameters shared by every backend
│       ├── swarm_core.py             # mission logic: sensing, fire, maps, rewards, resets, metrics
│       ├── swarm_env.py              # Isaac Lab env: robots, RayCasters, actuation
│       ├── forest.py                 # LARIAD-style forest tile (hilly ground, trees, rocks)
│       ├── fire.py                   # fire spread / suppression grid, one per env, on the GPU
│       ├── mission.py                # LiDAR, thermal readings, smoke and wind, fire priority
│       ├── consensus.py              # per-robot heat / smoke / occupancy maps merged over radio links
│       ├── classical.py              # classical multi-robot navigation baselines (no learning)
│       └── agents/                   # skrl MAPPO / IPPO configs
├── tests/                            # local unit tests (no simulator needed)
└── tutorial/tutorial.md              # step-by-step Torch walkthrough
```

## The task

| | UAVs (`uav_0..2`) | Ground robots (`ugv_0..5`) |
| --- | --- | --- |
| Model | Crazyflie 2.x quadrotor (`cf2x.usd`), spinning propellers, holds level attitude at 10, 11 or 12 m | Nova Carter (`nova_carter.usd`), two driven wheels and two swivel casters |
| Control | velocity controller applies a world-frame force to the body, gravity compensated | differential drive: speed and yaw rate become left/right wheel-velocity targets |
| Action (2) | horizontal velocity, up to 2 m/s | forward speed up to 1 m/s, yaw rate up to 2 rad/s |
| Sensor | downward thermal + depth camera, 17 x 17 rays over 12 x 12 m (trunk tops become obstacles, ground it reaches becomes free), smoke | two 180-ray 2D LiDARs at 0.1 m and 0.3 m (pooled to 36 in the observation), 10 m range, smoke |
| Observation | position, velocity, thermal image max-pooled to 5 x 5, its own 8 x 8 heat and priority maps, 4 x 4 coverage map, smoke (level, gradient), wind, radio links, the other UAVs' positions, 8 x 8 map of how stale each area of its heat map is | estimated position (IMU/wheel odometry + LiDAR map match, no GPS), velocity, heading, 36 ranges, its own 8 x 8 heat and priority maps, 4 x 4 coverage map, smoke (level, gradient), wind, radio links, the other ground robots' positions, its drone-issued goal (offset, valid, age) |

- **Forest:** each environment sits on a 20 x 20 m tile built the way the LARIAD Offroad-Nav terrain
  generator does it: Perlin fBm hills, birch, spruce and pine at 22-30 trees per 100 m² (about 90-115 trunks and rocks per tile, every
  trunk and rock at least 1.0 m clear of the next, so a Carter fits through each gap but only just). The middle 3 m is a flat
  clearing near the west edge of the tile (5 m left of centre), where the team starts. The hills use LARIAD's default noise (6 octaves,
  persistence 0.3) and are 0.75-1.5 m high; slopes stay under about 20° so the Carters can drive. Trees are
  4-7.5 m tall, below the UAV's 10 m flight height. There are 64 different tiles. Training uses trunk
  meshes. The video uses LARIAD's own assets: its textured ground, autumn-park sky, birch and Douglas fir
  trees (LARIAD's spruce file has no usable geometry, so spruce trunks get a Douglas fir), rock model,
  and an understory of bushes, blueberry clusters and grass at random spots (30 shrub spots and 20
  grass patches per 100 m²). Each model is loaded once without its collision settings and repeated.
- **Fire:** a 1 m grid per environment. Three zones ignite at random cells at least 5 m from the
  start clearing and 2 m from the tile edge, so the team has to cross the forest to reach them. During the episode new zones ignite at random unburned cells (2 % chance per second, up to
  4 zones, one per ground robot). Spread follows the cellular-automaton model of Alexandridis et al.
  (2008, Applied Mathematics and Computation 204): each of the 8 neighbours ignites with
  p = p_h (1 + p_veg)(1 + p_den) p_w p_s, with p_h = 0.58, wind p_w = exp(0.045 V) exp(0.131 V (cos θ - 1)),
  slope p_s = exp(0.078 θ_s) from the terrain under each cell, and patchy vegetation type and density
  maps drawn per forest. One automaton step is 34 s of real time, so a calm, flat cell catches from one
  burning neighbour with 2.5 % chance per second as before; wind (1-4 m/s) and uphill slopes speed it up.
  Hot cells also throw embers downwind (spotting, as in Alexandridis et al. 2011): a new spot fire lands
  an exponentially distributed distance downwind and becomes a new zone. The UAVs give cells downwind of
  mapped fire extra search value, so they look where spot fires are likely. Suppression is unchanged.
- **Fire service:** modelled on Fire as a Service (Wagner et al., IROS 2026; no code is published, so
  this is a small re-implementation). While a replay is recorded, `scripts/fire_service.py` runs as its
  own process and talks to the simulator over a local socket. The simulator sends it the fire grid and
  robot positions 30 times per second and never waits for an answer; an update is skipped if the
  service is busy. The service returns heat release (500 kW/m² of burning ground, 2.5x where a tree
  stands), flame height (Heskestad), radiant heat flux (30 % radiant fraction, point-source falloff),
  a 0-100 costmap (0-83 kW/m², averaged over about 60 updates, as in the paper), smoke carried by the
  wind, and each robot's heat dose (flux integrated over time). Training still uses the GPU fire grid.
- **Smoke and wind:** each environment draws a wind of 0.5-2 m/s from a random direction. Burning
  cells emit smoke, which the wind carries, spreads a little and fades (15 s). Every robot reads the
  smoke where it is and its gradient. UAVs are rewarded for reaching smoke over fire nobody has mapped
  yet, so following the plume upwind leads them to new fires.
- **Thermal confirmation:** only the UAVs' thermal cameras measure fire intensity. The ground
  robots carry no thermal sensor: they learn where fire is, and how strong it is, only from the
  UAV maps relayed to them and the goals the UAVs post. Fire priority uses only what the team has
  mapped (cells seen hot count as burned), not the true fire state.
- **Consensus maps:** the forest is unmapped at the start: no robot is given the trees or the ground.
  Every robot keeps its own heat map, smoke map (each cell stamped with the time it was seen) and a
  0.25 m log-odds terrain map built only from its own sensors. A UAV's thermal ray that stops above
  2.2 m hit a trunk top (+2); one that reaches the ground marks that spot free (-1). Under a closed
  crown the ray sees nothing: about half of each crown (in 1 m patches) is closed, so from above the
  UAVs only see the trails between crowns. The UAVs fly above the canopy with GPS (0.5 m noise, 5 Hz
  fixes blended into a dead-reckoned estimate) and place what they see with that estimate. A Carter's
  LiDAR hit marks an obstacle (+3) and every cell the beam crossed free (-1); a hit counts only when
  both LiDARs see it at the same range (within 0.25 m): a trunk or rock is vertical, a hillside is
  not. Each robot's own layer is capped at +12 / -3, so a LiDAR wall outvotes a drone's blurry free
  reading. Robots in radio range swap maps each step (UAV-UAV 60 m, UAV-ground 30 m, ground-ground
  10 m, 5 % of messages lost): each robot keeps the newest copy of every teammate's layer and the map
  it plans on is the sum of the layers, so every sensor counts once (sensor fusion, not a vote).
  Heat and smoke keep the newest reading. A cell is an obstacle at +3 or more, free at -2 or less,
  unknown in between. News travels one hop per step, so a robot out of range plans on an old map.
- **Localization:** a ground robot does not know its true position and has no GPS under the canopy. It
  integrates IMU and wheel odometry (5 % noise) and then shifts its
  estimate by up to 0.5 m to where its LiDAR scan best lines up with the obstacles on its own fused map
  (its earlier scans plus what the UAVs and the other Carters mapped). The estimate is what it
  observes, writes its maps with and broadcasts to the team; the UAVs cannot see the Carters under the
  canopy and only know where they are from these radio reports; `loc_error` in the
  metrics is the mean distance between estimate and truth.
- **Drone goals:** every step each UAV ranks the fires on its own map by size (the summed priority
  within 2 m of each peak), gives each fire ground robots in proportion to its size (about one per
  1.5 units, at least one, never more than its share of the four) and leaves spare robots to explore.
  It uses the positions the robots report and posts the assignments, stamped with the time, on a goal board. The board travels over radio like
  the maps, the newest goal winning, so a goal reaches a ground robot only through a chain of links.
  A goal older than 10 s is dropped.
- **Fire priority:** each burning cell the team has mapped gets a priority of its heat x (0.25 + the
  share of its four neighbours that are unburned forest with fuel). Cells on the edge of the fire, where
  it will spread next, rank highest, and a fire's weight is the sum over its cells, so a large front
  outranks a single hot cell. Targets stay 2 m inside the tile edge.
- **Drone monitoring:** fires change, so a UAV keeps revisiting them. Every cell of a UAV's map has
  an age (time since anyone saw it). The value of an area is its staleness (age / 20 s, capped at 1)
  x (0.2 + 4 x heat), plus 1.2 for forest no UAV has ever seen, so the UAVs first explore the whole
  tile and then cycle between hotspots. Each UAV heads for the best value / (distance + 4) at least
  6 m from the other UAVs' choices and keeps its current target (1.5x bonus) until it gets there, so
  it does not switch back and forth.
- **Smoke seeking:** when a UAV smells smoke (level above 0.05 and a clear gradient) that does not
  lead to fire already on its map, it climbs the smoke gradient: it sets a target 4 m up the gradient,
  kept 2 m inside the tile, and holds it for 3 s or until it arrives, so one noisy reading does not
  turn it around. Its thermal camera then confirms the fire and its intensity, and only then does the
  fire enter the map and get ground robots.
- **Geofence:** near the tile edge (1.5 m) any command pointing out of the tile is dropped and a UAV
  is pushed back in. This applies to the learned policy too, so a policy cannot end the episode by
  flying a drone off the tile. The 8 x 8 priority map is part of every robot's observation.
- **Reaching fire spots:** a fire zone counts as reached when a ground robot is within 4 m of it. The
  episode records when each zone ignited and when it was first reached, the time until every zone was
  reached, and the time until the fire was out.
- **Coverage map:** the tile is split into 4 x 4 sections of 5 x 5 m; a section counts as reached
  once any robot has been in it.
- **Suppression:** a ground robot moving slower than 0.15 m/s reduces fire within 3 m by 0.5
  intensity per second.
- **Team reward:** fire suppressed, new hotspots found, +0.5 per metre the ground robots close on the
  known hotspots (weighted by priority), +10 for each fire zone reached (scaled from 0.5x to 1x by how
  high its priority ranks), +1 for each new section reached, -0.05 for each newly burned cell (forest destroyed),
  -1 each time a ground robot comes within 0.5 m of a tree or rock or 1 m of a teammate, -0.05 per
  robot per step while it stays that close, time, and a bonus when the fire is out. (Penalising every
  step near a trunk at -2 made standing still the best policy in a dense forest.)
  The UAVs also earn 20 x the drop in the team's mean monitoring value (fresh looks at stale fire
  and first looks at unseen forest), so hovering over one fire stops paying once it has been seen.
  Each ground robot earns +2 per metre it closes on the goal a UAV sent it.
  Progress terms reward a change, not a standing distance, so ending the episode early never pays.
- **Episode end:** the fire is out, or a robot leaves its tile or flips (-20), or 60 s pass.
- **Training stops when it converges:** once per episode length (600 steps) `train.py` compares the
  mean return of the episodes that ended in that window with the best so far. A whole episode per
  window keeps the mix of early terminations and time-outs the same from check to check (a shorter
  window swung between the two). After 6 checks in a row without a 2 % gain (and at least 12000 steps),
  or after 4.5 h of training (`--max_hours`, under the 5 h Slurm cap), it saves a checkpoint and stops
  (`--converge_patience`, `--converge_tol`, `--converge_min` change this). Training runs 1024 forests
  for up to 24000 steps (24-step rollouts, so up to 1000 policy updates) and starts with a smaller action
  noise (std 0.5 instead of 1). Each
  finished batch of episodes is written to `convergence.csv` in the run folder (return, spots reached,
  time to reach all, burned cells, episode length, collisions, robots that left the tile or flipped,
  mean ground-robot speed `ugv_speed`, localization error `loc_error`, ...).
- **Classical baselines:** `classical.py` drives the same robots without learning. All methods share
  one task allocation: targets are the peaks of the priority map, weighted by fire size. A ground
  robot within 3 m of a burning cell (its suppression reach) stays on that fire until it is out, up
  to the fire's robot cap, nearest first. Every other fire then gets its nearest free robot, and the
  rest are assigned greedily by size / (distance to the fire's edge + 2), at most as many robots per
  fire as its size calls for. A robot is not sent into the middle of a fire: its goal is a point
  1.5 m outside the nearest burning cell of its fire on its own side, and teammates on the same fire
  take cells at least 1.5 m apart, so they work in from different sides. As the edge cells go out the
  goal moves inward. A ground robot that holds a valid drone goal drives to it instead. They plan
  from the estimated positions on the ground robots' fused map, not the true forest, with a 0.75 m
  keep-out band along the tile edge. Obstacles are grown by 0.4 m (a round kernel, so 1 m gaps stay
  open), unknown cells cost three times as much as cells seen free and burning cells four times, so
  paths go around a fire rather than through it. Every 1 s one UAV (in turn)
  plans a trail on its own fused map from each Carter's reported position to its goal, favouring
  ground it has seen through the canopy, and posts it as up to 16 waypoints 0.75 m apart. A Carter
  with a fresh trail (under 3 s old) still plans all the way to its goal on its own map, but cells
  along the trail cost half, so it follows the trail where its LiDAR agrees and leaves it where
  its LiDAR finds a tree or a dead end. Each Carter also treats the other Carters' reported positions
  as 0.45 m obstacles, so two Carters meeting in a gap take different gaps instead of pushing. If a
  Carter that is more than 2 m from its goal moves less than 0.3 m in 3 s, it marks the spot 0.6 m
  ahead of it as blocked for 10 s and replans at once, so it backs off a blockage its sensors missed
  (a low rock, a teammate), backing up 0.6 m first unless its map shows something behind it (then
  it turns in place). The Carter itself also watches its own progress: if it has a drone goal more
  than 2.5 m away and its pose estimate moves less than 0.3 m in 3 s, it writes the cells 0.6 m ahead
  of it into its map as an obstacle (the wheels turn but it does not move), and broadcasts a help
  call with its position over the radio until it moves again. The nearest Iris that hears the call
  flies over the Carter (one helper at a time, the others keep monitoring). Its thermal scan maps the
  canopy gaps and trunks around the Carter, and its next trail for that Carter is planned on a map
  that now includes the blockage, so the trail leads round it. While an Iris is within 3 m and the
  Carter is under a canopy gap, the Iris sees the Carter's warm body in its thermal image and sends a
  GPS-referenced position (0.3 m noise, blended in at 5 % per update), which pulls a drifted pose
  estimate back. Trails are off in training. The UAVs run the monitoring rule above. The methods differ in how the ground robots move to their target:

  | Method | Family |
  | --- | --- |
  | Artificial potential field | APF (attraction to goal, repulsion from trunks and teammates) |
  | Harmonic potential field | Laplace field on the occupancy grid, no local minima |
  | Dijkstra wavefront + pure pursuit | grid search (A*/Dijkstra) |
  | Dijkstra + reciprocal velocity obstacles | VO / RVO collision avoidance between robots |
  | Dijkstra + dynamic window approach | DWA, sampled speed / turn-rate rollouts |
  | Probabilistic roadmap | PRM, 400 random nodes, shortest route on the roadmap |
  | Reynolds boids + goal seeking | separation, alignment, cohesion |
  | Laplacian consensus leader-follower | consensus on formation offsets around the lead robot |

  Not included: CBS/PBS (need a discrete-time grid world), RRT* (PRM covers sampling planners), ORCA
  (RVO covers it), TEB and MPC/CBF (need an optimiser per robot each step), PSO/ACO/GWO (search methods
  for allocation, not navigation).
- **Rates:** physics runs at 240 Hz, policy decisions at 10 Hz, and the sensors update at 10 Hz.

## Quick start on Torch

```bash
ssh at6287@login.torch.hpc.nyu.edu
cd ~ && git clone https://github.com/AshwikManojTatineni/wildfire_swarm.git && cd wildfire_swarm
./install.sh render   # once: both containers + robot models to /scratch/$USER/ncr_work (CPU job)
./train.sh smoke      # ~10 min: random actions, checks the robots and forest load
./train.sh preview    # see the terrain before training: random actions, rendered on an L40S
./train.sh            # two jobs side by side: MAPPO training, and all 8 classical methods in Pegasus
./train.sh pegasus logs/results/<date> policy   # after training: the policy, added to the same table
./train.sh resume logs/results/<date>           # optional: Isaac Lab comparison, render and graphs
```

`./train.sh` submits exactly two jobs, which run at the same time: MAPPO training in Isaac Lab, and one
L40S Pegasus job that runs all eight classical planners (four Isaac Sim processes at a time) and writes
`pegasus/pegasus_comparison.md`, `.csv` and `.png`. When training is done, `./train.sh pegasus <run>
policy` runs the trained policy in Pegasus on the same forest, fires and start, and rebuilds the table
and chart with it. `PEGASUS_ARGS="--video" ./train.sh` adds a chase video for each classical method.

`./train.sh resume <run>` adds the Isaac Lab comparison over 16 forests: up to three evaluation jobs
(each records the policy once, then compares methods until 95 min have passed, saving each method as it
finishes; the next job carries on with the rest), the L40S render, and a CPU job that draws the graphs
and videos. Everything lands in one folder:

```
logs/results/<date>/
├── swarm.mp4             # the trained policy in forest 0, path-traced (900 steps = 90 s)
├── map.mp4               # the same run as a live map: fire, smoke, maps, radio links, robot paths
├── replay.npz            # what both videos are made from
├── comparison/           # graphs: coverage vs time, spots reached, time to reach all; results.npz
├── methods/
│   ├── all_methods.mp4   # every method side by side on the same forest and fire
│   ├── <method>.mp4      # one map video per method (policy and each classical planner)
│   └── replays/          # their recordings
├── convergence/          # convergence.csv, return / spots curves, TensorBoard events
└── pegasus/              # the Pegasus comparison: classical methods from `./train.sh`, policy added later
```

Copy it to your laptop with:

```bash
scp -r at6287@login.torch.hpc.nyu.edu:wildfire_swarm/logs/results/<date> .
```

`swarm.mp4` replays the newest checkpoint in forest 0 with the fire, flames and smoke rebuilt from the
recording; the robots move exactly as the policy drove them in training's simulator.
`./train.sh train` trains only; `./train.sh evaluate` and `./train.sh render` run the later steps alone.

The full walkthrough is in [tutorial/tutorial.md](tutorial/tutorial.md).

## Isaac Sim 6.2 + Pegasus run

The same mission also runs outside Isaac Lab on Isaac Sim 6.2 with Pegasus Simulator (ported to the 6.2
core APIs, `containers/pegasus_port/`). The three UAVs are Pegasus Iris multirotors with rotor-level dynamics
and a geometric velocity controller; the four UGVs are 6.2 Nova Carters driven through wheel velocity targets.
The forest is built like the Isaac Lab render: LARIAD birch, spruce and fir models on each trunk of the
forest tile, rocks, bushes, blueberry and grass, textured ground and an HDR sky, mirrored 12 m past each
edge. Crowns are widened (`--canopy_spread`, default 1.6) so the canopy closes over the Carters; from above
only the fire's glow and lights show through. The trunk, rock and terrain meshes are the physics colliders
and the LiDAR/thermal ray targets, as in training. Each Iris's thermal readings come from rays that pass
the foliage, like the Isaac Lab sensor (`--thermal camera` uses an RTX depth camera instead, which the
canopy blocks); the closed part of the canopy (from the real trunk positions and the crown size) hides
the ground and trunk tops from those rays. The team starts with no map and builds the fused map above
from the Iris thermal rays and the Carter LiDARs. The drones post a goal and a scanned trail for each
Carter on the shared boards, which reach the Carters over the radio links (range and loss as in
training); each Carter localizes with IMU odometry and LiDAR scan matching against that map and
reports its position back. `--video` writes a chase-camera video with markers for every Iris and
Carter, the radio links, the goals, the trails and each Carter's IMU+LiDAR estimate, an aerial view
from Iris 0 and the three thermal views.
The mission logic (fire, sensing, shared maps, localization, rewards, metrics) is the shared
`swarm_core.py`, so planners and a trained MAPPO checkpoint run unchanged. Thermal and LiDAR rays are cast
with warp against the forest mesh using the same patterns as the Isaac Lab RayCasters.

```bash
./install.sh pegasus
sbatch pegasus.slurm dijkstra --video            # one method
sbatch pegasus.slurm policy                      # newest best_agent.pt under logs/skrl/ncr_swarm
./train.sh pegasus                               # one job: policy (if trained) + all eight classical planners
./train.sh pegasus classical                     # one job: the eight classical planners only
./train.sh pegasus logs/results/<date> --video   # into a training run's folder, with chase videos
PARALLEL=8 ./train.sh pegasus classical          # all eight at once (PARALLEL=2 if the GPU runs short)
```

`./train.sh pegasus` submits a single L40S job (2 h limit). It runs every method in its own Isaac Sim
process, four at a time on the one GPU (`PARALLEL`, default 4; one process leaves most of the GPU
idle), each on the same forest, fires and start (`SEED`, default 0). A method that crashes does not
stop the others. Each method's console output goes to `log_<method>.txt`, and GPU use every 30 s to
`logs/gpu_<job>.csv`. A comma list (`dijkstra,dwa,prm`) runs just those. When all are done,
`pegasus_comparison.md`, `.csv` and `.png` are built from every finished run in the folder: fire spots
reached, time to reach them all, fire out and when, cells burned and still burning, area searched,
collisions, Carter speed and pose error, how much of the forest the team mapped, help calls, and wall
time. The policy is the MAPPO checkpoint trained in Isaac Lab, run unchanged on the Pegasus robots.
Isaac Lab has no canopy occlusion, scanned trails or help calls (trails are off in training and the
policy never reads them), so the Pegasus rows show how each method copes with the photoreal forest,
real Iris and Carter dynamics and the closed canopy.

One forest, one episode per job. A single `sbatch` run writes to `logs/results/pegasus_<job>/`: metrics JSON, a replay
npz of the map frames, and `pegasus_<method>_map.mp4`, the team's live map drawn with the same renderer as
the Isaac Lab runs, with the team's fused terrain map growing from nothing (seen free, obstacle,
unknown, true trunks as faint rings for comparison), true and mapped fire, smoke, coverage, radio
links, each Carter's drone-issued goal and scanned trail, and its IMU+LiDAR position estimate
(`--no_map` skips it). The metrics JSON adds `map_known`, `map_trunk_cells_found`,
`map_false_obstacles` and `canopy_closed`. Physics runs at 240 Hz with 24 substeps per 0.1 s mission step.

## Cluster resources

| Job | Request |
| --- | --- |
| `install.sh` | CPU only: 10 cores, 32 GB RAM, 2 h cap |
| `train.sh`, `train.sh smoke` | 1 GPU (`--gres=gpu:1`, any type), 10 cores, 20 GB RAM, 5 h cap; training stops itself at 4.5 h |
| `train.sh compare` / `evaluate` (`train.sh resume`) | 1 GPU (any type), 10 cores, 20 GB RAM, stops itself after 95 min; simulation only |
| `train.sh video`, step 1 (`record`) | 1 GPU (any type), 10 cores, 20 GB RAM, 45 min cap |
| `train.sh video`, step 2 (`render`) | 1 L40S (`--gres=gpu:l40s:1`, RT cores), 10 cores, 32 GB RAM, 2 h cap |
| `post.slurm` (graphs, map videos, mp4 encoding) | CPU only: 10 cores, 32 GB RAM, 1.5 h cap |

**GPU jobs only simulate or render.** Torch cancels GPU jobs whose average use stays under 50 % for
2 h. Drawing graphs, map videos and encoding mp4s uses only the CPU, so that work runs in its own CPU
job (`post.slurm`) after the GPU jobs. Every GPU job logs its use each minute to
`logs/gpu_<id>.csv` and prints the mean at the end; check it after a new kind of job.

**Why two Isaac Lab versions:** Isaac Sim 5.1's renderer crashes (`librtx.scenedb`) on NVIDIA drivers
newer than the 580 series, and Torch's L40S nodes run driver 610. Isaac Sim 6.2 (Isaac Lab 3.0) renders
there, so only the video's render step uses it; training and the recording stay on 2.3.2.
`./train.sh rtx3` checks that Isaac Sim 6.2 renders on an L40S (one frame to `logs/rtx_probe/frame.png`).

Both jobs use account `torch_pr_742_tandon_advanced`. Training uses 1024 parallel environments and the smoke test 2048 (each has 7 robots); `logs/gpu_<job>.csv` and the last line of the job log show the mean GPU use, which Torch expects above 50-60 %.
Change that with `./train.sh train --num_envs 8192`. Extra arguments go straight to `train.py`.

## Local tests

```bash
python -m pytest -q      # forest, fire, sensing/map and classical planners; needs numpy, torch, trimesh
python scripts/eval/compare.py --backend kinematic --num_envs 6 --results out   # 2D stand-in, graphs and videos
```
