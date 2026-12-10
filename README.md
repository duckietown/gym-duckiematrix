# Gym-Duckiematrix

Run synchronized Duckiematrix simulations through a multi-entity callback
API or scalar and vector Gymnasium environments.

## Requirements

Use Python 3.12 or newer, `duckietown-sdk>=0.4.0,<0.5`, and
`duckietown-messages>=0.1.2,<0.2`. World I/O uses `dtps-http>=1.6.1,<2`.
Package installation requires compatible SDK and messages releases to be
available on PyPI.

On Linux, install the `libturbojpeg0` system package. From this checkout:

```bash
python3 -m pip install -e .
```

Start a compatible Engine and Renderer in Gym mode in the Duckiematrix:

```bash
dts matrix run --gym --standalone --embedded --no-tutorial --map loop
```

The Engine and Renderer must support the global `robot/gym/in` and
`robot/gym/out` session protocol used by the companion
[SDK integration](https://github.com/duckietown/duckietown-sdk/pull/6).

## Multiple Vehicles

`GymEnvironment` discovers vehicles and static entities. Its callback
receives one world-input dictionary per simulation session, with sensor
payloads under `entities`. Publish all vehicle actions together from that
callback:

```python
from threading import Event

from gym_duckiematrix import GymEnvironment

environment = GymEnvironment()

def on_world_input(world_input):
    actions = dict.fromkeys(environment.duckiebot_names, (0.2, 0.2))
    environment.step(actions)

environment.attach(on_world_input)
try:
    environment.start()
    Event().wait(10)
finally:
    environment.stop()
```

Actions are `(left_pwm, right_pwm)` tuples keyed by vehicle name. Static
entities are ignored. Duplicate and older sessions do not invoke the
callback. Call `stop()` explicitly when finished. Starting a stopped
environment resets its local session guards. After an Engine restart,
restart the Python client to establish fresh connections. A lower session
ID alone is treated as stale traffic; the protocol has no Engine-generation
identifier. Recreate the environment if the Engine's entity list or map
changed.

The finite-cycle demo reports frequency between completed cycles, excluding
startup latency:

```bash
MAX_COUNT=100 WAIT_TIMEOUT_SECONDS=30 python3 examples/gym_mode.py
```

## Parallel Environments

Use matching SDK, Gym, Engine and Renderer builds. Start the Engine with
the desired number of replicas; Python discovers that count and mapping:

```bash
dts matrix run --gym --standalone --embedded --map loop \
    --environments 4 --no-spectator-cameras
MAX_COUNT=100 WAIT_TIMEOUT_SECONDS=30 python3 examples/gym_mode.py
```

`--no-spectator-cameras` disables Main Camera and Bird View tiles and their
associated controls.
Robot camera and telemetry views remain available; sensor publishing and external
actuator control remain enabled.

`GymEnvironment.environments` exposes the SDK's immutable replica
manifest in numeric index order, preserving keys such as
`environment_2/map_0/vehicle_0`. `vehicle_names` follows that order rather
than sorting replica names lexicographically. Constructor discovery waits
for every advertised vehicle and rejects missing or inconsistent metadata.
Each replicated `step(actions)` must command every advertised vehicle;
its input callback requires every vehicle's entity payload in that session.
The source `loop` map uses DB21M, matching the bridge's default SDK model.

The bridge also accepts `WorldEntityOutput` models built by its existing
SDK vehicles. Inside the same world-input callback, use either
`step(actions)` or this command path once for the complete batch:

```python
vehicles = environment.vehicles
commands = {}
for name, vehicle in vehicles.items():
    commands[name] = vehicle.make_world_entity_output(
        left_pwm=0.0, right_pwm=0.0, reset_state=True,
    )
environment.step_commands(commands)
```

Both paths use the same global session and output transport, including
when SHM is selected. `environment.vehicles` returns a copy of the vehicle
mapping without starting additional sensor or actuator streams.

## Vector Gymnasium API

Use one `DuckiematrixDB21JVectorEnv` per Engine for the Duckiebot
camera lane-following task. The adapter discovers the slots and publishes a
single complete batch. It requires one Duckiebot and a 640x480 robot camera
per replica. A singleton also uses batched spaces. Set `max_episode_steps`
to a positive integer. Use DTPS with `host` and `port`; start the Engine
and Renderer separately.

```python
from gym_duckiematrix.db21j_vector_env import DuckiematrixDB21JVectorEnv

env = DuckiematrixDB21JVectorEnv(max_episode_steps=128)
try:
    obs, info = env.reset(seed=7)
    obs, rewards, terminated, truncated, info = env.step(
        env.action_space.sample(),
    )
finally:
    env.close()
```

By default the step that ends an episode returns the current camera
observation. On the next step (`NEXT_STEP`), those slots reset with zero
wheel PWM while the active slots step. Exclude rows marked by `info["reset_mask"]` from
replay and losses. The Engine still integrates the global tick; this is
not a general per-slot physics freeze for arbitrary robot models.

Both scalar and vector adapters accept `observation_delay_steps=N`.
Only the camera image returned to the policy is delayed. Early steps
reuse that episode's reset image until the history fills, and each
reset clears only its own history. With delay enabled,
`info["observation_age_steps"]` reports the actual age per slot. Rewards,
termination, odometry, and lane-expert telemetry still use the current
step. Zero (the default) keeps immediate observations.

Both Duckiebot adapters reward signed velocity along the selected lane
minus ten times the absolute lateral deviation from its centerline.
Motion against the lane direction reduces the reward; sideways motion
does not count as progress. The adapters read the Engine's retained
`map/delta_time` (its Gym step duration) over DTPS at startup, even when
using SHM for world I/O. Client and camera delays do not change the
reward for the same transition.

After `reset()` or `step()`, `env.lane_errors()` reports the same slot
order as the camera batch. It returns an `(N, 2)` `float32` array of
signed lateral offsets (meters) and heading errors (radians), plus an
`(N,)` boolean lane-validity mask. Positive means right of the lane
center or tangent. Off-lane rows have zero readings and a false mask.
This privileged telemetry is for simulator experts and diagnostics; it
does not change the camera observation or advance the simulator.

Use `reset(options={"poses": [...]})` to supply one explicit pose or
`None` per slot, or `reset(seed=7, options={"pose_choices": [...]})` to
sample from a nonempty list of known valid starts on reset and autoreset.
For example, `{"x": 0.88, "y": 0.185, "yaw": 0.0}` is the `loop` spawn.
Coordinates are in the Engine's reported frame, with yaw in radians.
An explicit `source` in a pose mapping must match that frame.
Slot streams are independent and reproducible for the same seed and
Engine port. Without poses, each slot uses its authored spawn.

For maps with authored lane starts, pass `env.lane_start_choices()` as
`pose_choices`. This reads the connected map without stepping or resetting.
The adapter validates direct `lane_start_*` child frames of an origin-aligned
tile map: flat `x`, `y` (meters), and `yaw` (radians) on a straight or curve
tile, within 3.5 cm of lane center and 15 degrees of the lane heading.
Replicas in one Engine must have matching choices. This does not check robot
clearance or route connectivity. Load each distinct layout in its own Engine.

Run exactly one global Gym publisher per Engine. Do not wrap separate
scalar clients against one Engine in `SyncVectorEnv` or `AsyncVectorEnv`.
The Engine does not enforce a run-bound exclusive lease. The scalar and
vector adapters reject skipped sessions rather than rewarding the wrong
tick. Restart the simulation and recreate the client after an uncertain
step.

### Per-episode domain randomization

The vector adapter accepts an optional `episode_sampler` callable. It
receives an `EpisodeSeed` (run seed, logical replica ID, and episode index)
and returns `EpisodeSettings` from `gym_duckiematrix.episode`. Supply a
stable `replica_namespace` per Engine when coordinating multiple Engines.
The sampler runs only for resetting slots, including `NEXT_STEP` autoresets.

Settings can carry `CameraExposure(sensor="front_center", offset_ev=...)`
from `duckietown_messages.simulation`, an integer `observation_delay_steps`
in `0..32`, or both. Exposure needs matching SDK, Engine, and Renderer
builds. The reset will not return an image if the Renderer cannot confirm
that reset's camera setting. Zero EV restores the unmodified image.
A sampled delay of zero returns the current image with age zero and,
like positive sampled delays, conflicts with any explicit fixed delay.

For policy-only camera effects, pass `camera_effects=CameraEffectsSettings(...)`.
Use `fit_decoded_rgb_calibration` from `gym_duckiematrix.camera_calibration`
with distinct stationary RGB capture stacks keyed by reference gray level
(including 0 and 255) at a known gain and exposure. Pass the result as
`decoded_rgb_calibration` instead of `noise_std_8bit`. This fits brightness
response and temporal pixel/row noise in decoded RGB, not a sensor or
exposure model. The settings and seed replay together; image delivery
holds the already-processed frame and does not resample its noise.

On reset, `info["domain_randomization"]` contains one record per slot
that received settings (and `None` for other slots). It reports the seed
inputs, scenario and layout, pose, session, and realized settings. To
replay, pass the recorded `"pose"` and `"settings"` values in slot order
as `reset(options={"poses": [...], "episode_settings": [...]})`. Reuse the
same scenario and any fixed delay. A `None` entry for `episode_settings`
uses the normal sampler if one is configured.

## Single-Duckiebot Gymnasium API

```python
from gymnasium.wrappers import TimeLimit

from gym_duckiematrix.db21j_env import DuckiematrixDB21JEnv

environment = TimeLimit(
    DuckiematrixDB21JEnv(entity_name="map_0/vehicle_0", timeout=10.0),
    max_episode_steps=100,
)
try:
    observation, info = environment.reset()
    terminated = truncated = False
    while not (terminated or truncated):
        action = environment.action_space.sample()
        observation, reward, terminated, truncated, info = environment.step(
            action,
        )
finally:
    environment.close()
```

The default environment opens no window and does not import Matplotlib.
With `render_mode=None`, `render()` returns `None`.
Use `render_mode="human"` for a lazily created camera window or
`render_mode="rgb_array"` to return the current RGB image from `render()`.
The rollout example explicitly selects human rendering.

Set `camera_width` and `camera_height` to the renderer's image dimensions;
the defaults are 640 by 480. Both accept positive Python or NumPy integers.
These options define the observation space and validate incoming images;
they do not resize images or reconfigure the renderer. Actions must contain
two finite values; values outside `[-1, 1]` are clipped before applying the
existing 0.4 motor scaling.

The environment consumes an image and pose from the same world-input
session. Map-layer, step-duration, and world-state reads use
the positive `timeout` in seconds; unavailable data raises `TimeoutError`,
and invalid step-duration data or an incomplete session raises
`ValueError`. An incomplete session error identifies the entity and
session. Reaching a non-drivable tile or leaving the map terminates the
episode with the configured `out_of_road_penalty`.

The scalar wrapper rejects replicated Engines before creating publishers.
Use the vector adapter for replicated training. Both APIs accept
`host` and `port` for discovery, SDK map components and world transports,
for example `DuckiematrixDB21JEnv(host="engine.example", port=7601)`.

Run `python3 examples/db21j_rollout.py` for a bounded random rollout. The
obsolete `gym_duckiematrix.DB21J` and `gym_duckiematrix.db21j` modules have
been removed. Import the class from `gym_duckiematrix.db21j_env`; replace
the legacy `headless` option with `render_mode`.

## Shared-Memory Transport

Both environments default to network DTPS on `127.0.0.1:7501`, regardless
of `DTSHELL_SHM_PATH`. Select native shared memory explicitly with
`GymEnvironment(shm_path="/tmp/duckiematrix-gym")` or the same keyword on
`DuckiematrixDB21JEnv`. The selected transport is logged at INFO level.
Give the Engine and Python process the same base path. The examples accept
the separate, opt-in `GYM_SHM_PATH` variable:

```bash
export GYM_SHM_PATH=/tmp/duckiematrix-gym
dts matrix run --gym --standalone --embedded --no-tutorial --map loop \
    --shm-path "$GYM_SHM_PATH"
python3 examples/gym_mode.py
```

The environment variable affects these examples, not the environment
constructors. An unset or empty `GYM_SHM_PATH` selects network transport in
the examples. DTPS uses separate
`<base>.world_input` and `<base>.world_output` channels. Both processes must
see the same backing files; containerized runs need a shared mount. This
requires the native shared-memory support in `dtps-http>=1.6.1,<2` and
matching engine/renderer changes. Shared-memory errors are reported without
falling back to network transport.

## Profiling

Call `GymEnvironment.enable_profiling()` and `print_profiling()` to report
application and transport timings. With the matching SDK review fixes,
tables show lifetime means alongside median and p95 latency from the last
200 samples. The sample windows are labeled explicitly. The retained first
WorldInput can be old, so its Engine-send-to-receive delay is a startup age,
not steady-state transport latency. Do not compare lifetime means alone.

Three-way intersection rewards use the corrected lane geometry in the
matching SDK checkout or release; the SDK regressions cover all six routes
and their orientation in the shipped sandbox map.

## Development Tests

Install `requirements.txt` after the matching SDK/messages packages are
available, then run `make test` from this checkout. The tests collect and
run without an engine. Live demos are in `examples/` and execute only when
run as scripts. Use `ruff check .` for the lint gate.
