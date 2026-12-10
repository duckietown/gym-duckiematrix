# Copyright (c) 2026 Duckietown contributors

"""The camera lane-following task across one Engine's environments."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, override

import numpy as np
from duckietown.sdk.robots.duckiebot import DB21J
from duckietown.sdk.utils.jpeg import JPEG
from duckietown.sdk.utils.lane_position import (
    LanePositionCalculator,
    MapInterpreter,
    NotInLane,
)
from duckietown_messages.geometry_3d import Transformation
from gymnasium import spaces
from gymnasium.error import ResetNeeded
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from numpy.typing import NDArray

from gym_duckiematrix._camera_effects import CameraEffects
from gym_duckiematrix._observation_delay import (
    FrameDelay,
    FrameDelivery,
)
from gym_duckiematrix._observation_delay import (
    observation_delay_steps as _validate_delay,
)
from gym_duckiematrix.db21j_env import (
    _ACTION_SIZE,
    _PWM_SCALE,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    _lane_coordinates,
    _lane_reward,
    _read_map_layers,
    _read_step_seconds,
    _require_reset_pose_frame,
    _reset_pose_from_option,
    _validated_reset_pose,
)
from gym_duckiematrix.episode import (
    MAX_SAMPLED_DELAY_STEPS,
    EpisodeSeed,
    EpisodeSettings,
)
from gym_duckiematrix.gym_environment import GymEnvironment
from gym_duckiematrix.utils import require_next_gym_session

if TYPE_CHECKING:
    from gym_duckiematrix.db21j_env import _LanePose

_CAMERA_SHAPE = (DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, 3)
_LANE_START_PREFIX = "lane_start_"
_MAX_START_OFFSET_M = 0.035
_MAX_START_HEADING_RAD = math.pi / 12


def _planar_map_pose(key: str, frame: object) -> dict[str, float]:
    if (
        not isinstance(frame, dict)
        or frame.get("relative_to") is not None
        or frame.get("unit") not in (None, "meters")
        or not isinstance(pose := frame.get("pose"), dict)
        or any(pose.get(axis, 0) != 0 for axis in ("z", "roll", "pitch"))
    ):
        message = f"Map frame {key!r} must be a flat pose in meters."
        raise ValueError(message)
    result: dict[str, float] = {}
    for axis in ("x", "y", "yaw"):
        value = pose.get(axis)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            message = f"Map frame {key!r} needs a finite {axis}."
            raise ValueError(message)
        result[axis] = float(value)
    return result


def _authored_lane_starts(
    calculator: LanePositionCalculator,
) -> tuple[dict[str, float], ...]:
    interpreter = calculator.map_interpreter
    tile_map = interpreter.tile_map_key
    frames = interpreter.frames_data["data"]
    starts: list[dict[str, float]] = []
    for key, frame in sorted(frames.items()):
        parent, _, name = key.rpartition("/")
        if parent != tile_map or not name.startswith(_LANE_START_PREFIX):
            continue
        pose = _planar_map_pose(key, frame)
        xyz = np.array([pose["x"], 0.0, pose["y"]])
        tile = interpreter.get_tile(*calculator.get_grid_coords(xyz))
        if tile is None or tile["kind"] not in ("straight", "curve"):
            message = f"Lane start {key!r} needs a straight or curve tile."
            raise ValueError(message)
        lane = calculator.get_lane_pos2(xyz, -pose["yaw"])
        if not (
            abs(lane.dist) <= _MAX_START_OFFSET_M
            and abs(lane.angle_rad) <= _MAX_START_HEADING_RAD
        ):
            message = (
                f"Lane start {key!r} is too far from the lane center "
                "or heading."
            )
            raise ValueError(message)
        starts.append(pose)
    if not starts:
        message = f"No authored lane starts in tile map {tile_map!r}."
        raise ValueError(message)
    if any(_planar_map_pose(tile_map, frames.get(tile_map)).values()):
        message = (
            f"Lane starts require tile map {tile_map!r} at the origin."
        )
        raise ValueError(message)
    return tuple(starts)


def _scenario_identity(
    tile_info: dict | None, names: Sequence[str],
) -> dict[str, str]:
    fields = ("manifest_sha256", "route_shape_sha256")
    digest_length = hashlib.sha256().digest_size * 2
    tiles = (tile_info or {}).get("data", {})
    identities = []
    for name in names:
        tile_map = tiles.get(name.rpartition("/")[0], {})
        identity = {
            field: tile_map[field] for field in fields if field in tile_map
        }
        if identity and (
            len(identity) != len(fields)
            or any(
                not isinstance(value, str)
                or len(value) != digest_length
                or any(char not in "0123456789abcdef" for char in value)
                for value in identity.values()
            )
        ):
            message = f"Invalid Gym scenario identity for {name!r}."
            raise ValueError(message)
        identities.append(identity)
    if any(identity != identities[0] for identity in identities[1:]):
        message = "An Engine's environments need matching scenario manifests."
        raise ValueError(message)
    return identities[0]


def _timestamp(value: object, label: str) -> float:
    if (
        not isinstance(value, (int, float)) or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        message = f"No finite {label} timestamp in the Gym observation."
        raise ValueError(message)
    return float(value)


def _pose_values(pose: Transformation) -> tuple[float, ...]:
    p, q = pose.position, pose.rotation
    return (p.x, p.y, p.z, q.w, q.x, q.y, q.z)


def _same_pose(expected: Transformation, actual: Transformation) -> bool:
    a, b = np.array(_pose_values(expected)), np.array(_pose_values(actual))
    qa, qb = a[3:], b[3:]
    for quaternion in (qa, qb):
        quaternion[:] /= np.max(np.abs(quaternion))
        quaternion[:] /= np.linalg.norm(quaternion)
    return bool(
        np.allclose(a[:3], b[:3], rtol=0, atol=1e-5)
        and np.isclose(abs(qa @ qb), 1.0, rtol=0, atol=1e-6),
    )


@dataclass(frozen=True, slots=True)
class _Reading:
    pose: Transformation
    pose_time: float
    camera_time: float

    def lane_pose(self) -> _LanePose:
        p, q = self.pose.position, self.pose.rotation
        return {
            "timestamp": self.pose_time,
            "position": {"x": p.x, "y": p.y, "z": p.z},
            "rotation": {"w": q.w, "x": q.x, "y": q.y, "z": q.z},
        }


def _require_lighting_receipts(
    entity: Mapping[str, object], episode: EpisodeSettings | None,
    session: int, vehicle: str,
) -> None:
    sun = episode.sun_direction if episode is not None else None
    leds = episode.ego_leds if episode is not None else None
    for field, label, expected in (
        ("sun_direction", "sun direction", sun),
        ("ego_leds", "ego LEDs", leds),
    ):
        if (error := entity.get(f"{field}_error")) is not None:
            message = f"Gym session {session}: {error}"
            raise RuntimeError(message)
        if (
            expected is not None
            and entity.get(f"applied_{field}") != expected.model_dump()
        ):
            message = (
                f"Gym session {session} did not confirm {label} for "
                f"{vehicle!r}. Use matching Engine and Renderer builds."
            )
            raise RuntimeError(message)


def _read_vehicle(
    entity: dict[str, Any], name: str,
) -> tuple[NDArray[np.uint8], _Reading]:
    camera = entity.get("compressed_image")
    if not isinstance(camera, dict) or not isinstance(
        data := camera.get("data"), bytes,
    ):
        message = f"No camera JPEG for {name!r} in the Gym observation."
        raise TypeError(message)
    header = camera.get("header")
    camera_time = _timestamp(
        header.get("timestamp") if isinstance(header, dict) else None,
        "camera",
    )
    frame = JPEG.decode(data)
    if frame.shape != _CAMERA_SHAPE or frame.dtype != np.uint8:
        message = (
            f"Invalid camera frame for {name!r}: {frame.shape} {frame.dtype}."
        )
        raise ValueError(message)
    pose = _validated_reset_pose(
        Transformation.model_validate(entity.get("pose")),
    )
    if pose.target != name:
        message = f"Expected pose for {name!r}, not {pose.target!r}."
        raise ValueError(message)
    return frame[:, :, ::-1], _Reading(
        pose, _timestamp(pose.header.timestamp, "pose"), camera_time,
    )


class DuckiematrixDB21JVectorEnv(
    VectorEnv[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32]],
):
    """Own one Engine's full Gym action stream for the Duckiebot task.

    On NEXT_STEP, finished environments reset with zero wheel PWM while
    the others step. A reset observation starts the next episode. It is
    not an action transition (`info["reset_mask"]`).
    """

    def __init__(  # noqa: PLR0913
        self,
        host: str = "127.0.0.1",
        port: int = 7501,
        *,
        max_episode_steps: int | np.integer[Any] = 128,
        timeout: float = 10.0,
        observation_delay_steps: int | None = None,
        episode_sampler: (
            Callable[[EpisodeSeed], EpisodeSettings] | None
        ) = None,
        replica_namespace: str = "",
    ) -> None:
        """Discover Duckiebots and configure optional reset sampling.

        Name each Engine with a stable ``replica_namespace`` when one
        workload controls several Engines. A fixed delay, including
        zero, cannot be combined with a sampled delay.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            message = "timeout must be finite and greater than zero."
            raise ValueError(message)
        if (
            not isinstance(max_episode_steps, (int, np.integer))
            or isinstance(max_episode_steps, bool)
            or max_episode_steps < 1
        ):
            message = "max_episode_steps must be a positive integer."
            raise ValueError(message)
        delay = None if observation_delay_steps is None else _validate_delay(
            observation_delay_steps,
        )
        self._bridge = GymEnvironment(host, port, vehicle_cls=DB21J)
        self.vehicle_names = tuple(self._bridge.vehicle_names)
        self.num_envs = len(self.vehicle_names)
        replicas = self._bridge.environments
        if (
            any(len(replica.vehicle_keys) != 1 for replica in replicas)
            if replicas else self.num_envs != 1
        ):
            message = (
                "Expected one Duckiebot per environment or one legacy bot."
            )
            raise ValueError(message)
        vehicles = self._bridge.vehicles
        self._vehicles = tuple(vehicles[name] for name in self.vehicle_names)
        layers = _read_map_layers(self._vehicles[0], timeout)
        replica_ids = tuple(replica.id for replica in replicas)
        self._replica_ids = tuple(
            f"{replica_namespace}/{item}" if replica_namespace else item
            for item in (replica_ids or self.vehicle_names)
        )
        self._scenario_names = (
            tuple(replica.source_map for replica in replicas)
            if replicas else (None,) * self.num_envs
        )
        self._layout = {key: layers.get(key) for key in ("tile_info", "tiles")}
        self._scenario_identity = _scenario_identity(
            self._layout["tile_info"], self.vehicle_names,
        )
        self._layout_digest: str | None = None
        self._step_seconds = _read_step_seconds(host, port, timeout)
        self._lanes = tuple(
            LanePositionCalculator(
                MapInterpreter(layers, tile_map_key=name.rpartition("/")[0]),
            )
            for name in self.vehicle_names
        )
        self.metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP}
        self.single_observation_space = spaces.Box(
            0, 255, shape=_CAMERA_SHAPE, dtype=np.uint8,
        )
        self.single_action_space = spaces.Box(
            -1, 1, shape=(_ACTION_SIZE,), dtype=np.float32,
        )
        self.observation_space = batch_space(
            self.single_observation_space, self.num_envs,
        )
        self.action_space = batch_space(
            self.single_action_space, self.num_envs,
        )
        self._port = port
        self._timeout = timeout
        self._max_episode_steps = int(max_episode_steps)
        self._session: int | None = None
        self._readings: tuple[_Reading, ...] = ()
        self._elapsed = np.zeros(self.num_envs, dtype=np.int64)
        self._done = np.zeros(self.num_envs, dtype=np.bool_)
        self._fixed_delay = delay
        self._frame_delays: list[FrameDelay | FrameDelivery | None] = [
            FrameDelay(delay) if delay else None for _ in self.vehicle_names
        ]
        self._camera_effects: list[CameraEffects | None] = [
            None,
        ] * self.num_envs
        self._episode_sampler = episode_sampler
        self._episode_indices = [-1] * self.num_envs
        self._choices: tuple[Transformation, ...] = ()
        self._rngs: tuple[np.random.Generator, ...] = ()
        self._has_reset = False
        self._failed = False

    def _check_available(self) -> None:
        if self.closed or self._failed:
            message = (
                "The vector environment is closed or its last Gym exchange "
                "failed. Recreate it; restart the Engine after a failed step."
            )
            raise RuntimeError(message)

    def _observe(
        self, settings: Sequence[EpisodeSettings | None] = (),
    ) -> NDArray[np.uint8]:
        message = self._bridge.observe(timeout=self._timeout)
        session: int = message["session_id"]
        require_next_gym_session(self._session, session)
        frames, readings = [], []
        for index, name in enumerate(self.vehicle_names):
            entity = message["entities"][name]
            exposure_error = entity.get("camera_exposure_error")
            if exposure_error is not None:
                error = f"Gym session {session}: {exposure_error}"
                raise RuntimeError(error)
            episode = settings[index] if settings else None
            exposure = episode.camera_exposure if episode is not None else None
            if exposure is not None and (
                entity.get("applied_camera_exposure") != exposure.model_dump()
            ):
                error = (
                    f"Gym session {session} did not confirm camera exposure "
                    f"for {name!r}/{exposure.sensor}. "
                    "Use matching Engine and Renderer builds."
                )
                raise RuntimeError(error)
            _require_lighting_receipts(entity, episode, session, name)
            dynamics_error = entity.get("vehicle_dynamics_error")
            if dynamics_error is not None:
                error = f"Gym session {session}: {dynamics_error}"
                raise RuntimeError(error)
            dynamics = (
                episode.vehicle_dynamics if episode is not None else None
            )
            if (
                dynamics is not None
                and entity.get("applied_vehicle_dynamics")
                != dynamics.model_dump()
            ):
                error = (
                    f"Gym session {session} did not confirm vehicle dynamics "
                    f"for {name!r}. Use a matching Engine build."
                )
                raise RuntimeError(error)
            frame, reading = _read_vehicle(entity, name)
            if self._readings:
                old = self._readings[index]
                if (
                    reading.camera_time <= old.camera_time
                    or reading.pose_time <= old.pose_time
                    or reading.pose.source != old.pose.source
                ):
                    error = (
                        f"Stale Gym observation or frame change for {name!r}."
                    )
                    raise RuntimeError(error)
            frames.append(frame)
            readings.append(reading)
        self._session = session
        self._readings = tuple(readings)
        return np.stack(frames)

    def _advance(
        self,
        actions: NDArray[np.float32],
        reset: NDArray[np.bool_],
        poses: Sequence[Transformation | None],
        settings: Sequence[EpisodeSettings | None],
    ) -> NDArray[np.uint8]:
        commands = {
            name: vehicle.make_world_entity_output(
                left_pwm=0.0 if resetting else float(left),
                right_pwm=0.0 if resetting else float(right),
                reset_state=bool(resetting),
                reset_pose=pose,
                **(
                    {"reset_camera_exposure": episode.camera_exposure}
                    if episode is not None
                    and episode.camera_exposure is not None
                    else {}
                ),
                **(
                    {"reset_sun_direction": episode.sun_direction}
                    if episode is not None
                    and episode.sun_direction is not None
                    else {}
                ),
                **(
                    {"reset_ego_leds": episode.ego_leds}
                    if episode is not None and episode.ego_leds is not None
                    else {}
                ),
                **(
                    {"reset_vehicle_dynamics": episode.vehicle_dynamics}
                    if episode is not None
                    and episode.vehicle_dynamics is not None
                    else {}
                ),
            )
            for name, vehicle, (left, right), resetting, pose, episode in zip(
                self.vehicle_names, self._vehicles, actions * _PWM_SCALE,
                reset, poses, settings, strict=True,
            )
        }
        self._bridge.step_commands(commands, expected_session_id=self._session)
        observation = self._observe(settings)
        for name, requested, reading in zip(
            self.vehicle_names, poses, self._readings, strict=True,
        ):
            if requested is not None and not _same_pose(
                requested, reading.pose,
            ):
                message = f"The Engine did not apply reset pose for {name!r}."
                raise RuntimeError(message)
        return observation

    def _sample_poses(
        self, reset: NDArray[np.bool_],
    ) -> tuple[Transformation | None, ...]:
        if not self._choices:
            return (None,) * self.num_envs
        return tuple(
            self._choices[rng.integers(len(self._choices))]
            if resetting else None
            for rng, resetting in zip(self._rngs, reset, strict=True)
        )

    def _prepare_episodes(
        self,
        reset: NDArray[np.bool_],
        replay: Sequence[EpisodeSettings | None] | None = None,
    ) -> tuple[EpisodeSettings | None, ...]:
        settings: list[EpisodeSettings | None] = []
        sampler = self._episode_sampler
        for slot, resetting in enumerate(reset):
            episode = replay[slot] if replay is not None else None
            if resetting and episode is None and sampler is not None:
                episode = sampler(self._episode_seed(slot, next_episode=True))
                if not isinstance(episode, EpisodeSettings):
                    message = "episode_sampler must return EpisodeSettings."
                    raise TypeError(message)
            if (
                episode is not None
                and episode.observation_delay_steps is not None
                and self._fixed_delay is not None
            ):
                message = "Fixed and sampled observation delays conflict."
                raise ValueError(message)
            if (
                episode is not None and episode.frame_delivery is not None
                and (self._fixed_delay or 0) > MAX_SAMPLED_DELAY_STEPS
            ):
                message = (
                    "Frame delivery requires a fixed delay of at most "
                    f"{MAX_SAMPLED_DELAY_STEPS} steps."
                )
                raise ValueError(message)
            settings.append(episode)
        return tuple(settings)

    def _episode_seed(
        self, slot: int, *, next_episode: bool = False,
    ) -> EpisodeSeed:
        return EpisodeSeed(
            self._run_seed,
            self._replica_ids[slot],
            self._episode_indices[slot] + int(next_episode),
        )

    def _finish_episodes(
        self,
        reset: NDArray[np.bool_],
        settings: Sequence[EpisodeSettings | None],
    ) -> list[dict[str, Any] | None]:
        records: list[dict[str, Any] | None] = [None] * self.num_envs
        for slot, (resetting, episode) in enumerate(
            zip(reset, settings, strict=True),
        ):
            if not resetting:
                continue
            self._episode_indices[slot] += 1
            effects = episode.camera_effects if episode is not None else None
            self._camera_effects[slot] = (
                CameraEffects(effects) if effects is not None else None
            )
            delay = (
                episode.observation_delay_steps
                if episode is not None else None
            )
            steps = delay if delay is not None else self._fixed_delay or 0
            delivery = episode.frame_delivery if episode is not None else None
            if delivery is not None:
                self._frame_delays[slot] = FrameDelivery(delivery, steps)
            else:
                self._frame_delays[slot] = (
                    FrameDelay(steps) if steps or delay is not None else None
                )
            if episode is None:
                continue
            if self._layout_digest is None:
                layout = json.dumps(
                    self._layout, sort_keys=True, separators=(",", ":"),
                )
                self._layout_digest = hashlib.sha256(
                    layout.encode(),
                ).hexdigest()
            pose = self._readings[slot].pose
            pose_values = pose.model_dump(
                include={"source", "position", "rotation"},
            )
            for part in ("position", "rotation"):
                pose_values[part].pop("header", None)
            records[slot] = {
                **asdict(self._episode_seed(slot)),
                "entity": self.vehicle_names[slot],
                "scenario": {
                    "source_map": self._scenario_names[slot],
                    "tile_map": self.vehicle_names[slot].rpartition("/")[0],
                    "layout_sha256": self._layout_digest,
                    **self._scenario_identity,
                },
                "session_id": self._session,
                "pose": pose_values,
                "settings": episode.model_dump(),
                "observation_delay_steps": steps,
            }
        return records

    def _info(
        self, reset: NDArray[np.bool_], records: list[dict[str, Any] | None],
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "reset_mask": reset.copy(),
            "pose": np.array([
                _pose_values(item.pose) for item in self._readings
            ]),
        }
        if any(self._frame_delays):
            info["observation_age_steps"] = np.array(
                [
                    delay.age if delay is not None else 0
                    for delay in self._frame_delays
                ],
                dtype=np.int64,
            )
            info["observation_capture_timestamp_s"] = np.array([
                buffer.timestamp if buffer is not None else reading.camera_time
                for buffer, reading in zip(
                    self._frame_delays, self._readings, strict=True,
                )
            ], dtype=np.float64)
        if any(records):
            info["domain_randomization"] = records
        return info

    def _policy_observations(
        self, frames: NDArray[np.uint8], reset: NDArray[np.bool_],
    ) -> NDArray[np.uint8]:
        if not any(self._frame_delays) and not any(self._camera_effects):
            return frames
        delivered = []
        for effects, delay, frame, resetting, reading in zip(
            self._camera_effects, self._frame_delays, frames, reset,
            self._readings, strict=True,
        ):
            processed = effects.apply(frame) if effects is not None else frame
            if delay is not None:
                processed = delay.push(
                    processed,
                    reset=bool(resetting),
                    timestamp=reading.camera_time,
                )
            delivered.append(processed)
        return np.stack(delivered)

    def lane_errors(self) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Return (lateral meters, heading radians) and a valid mask.

        Positive values point right of the lane center or tangent.
        Off-road rows are invalid. This telemetry is for experts
        and diagnostics; it is not part of the camera observation.
        """
        self._check_available()
        if not self._has_reset:
            message = "Call reset() before reading lane errors."
            raise ResetNeeded(message)
        errors = np.zeros((self.num_envs, 2), dtype=np.float32)
        in_lane = np.zeros(self.num_envs, dtype=np.bool_)
        for slot, (calculator, reading) in enumerate(
            zip(self._lanes, self._readings, strict=True),
        ):
            try:
                position = calculator.get_lane_pos2(
                    *_lane_coordinates(reading.lane_pose()),
                )
            except NotInLane:
                continue
            errors[slot] = (position.dist, position.angle_rad)
            in_lane[slot] = True
        return errors, in_lane

    def lane_start_choices(self) -> tuple[dict[str, float], ...]:
        """Return the map's authored poses for ``reset(options=...)``.

        Starts are flat ``lane_start_*`` child frames in meters, aligned
        with a straight or curve lane in an origin-aligned tile map.
        Map authors still need to verify route and collider clearance.
        """
        self._check_available()
        choices = tuple(_authored_lane_starts(lane) for lane in self._lanes)
        if any(starts != choices[0] for starts in choices[1:]):
            message = (
                "Environments must have matching authored lane starts."
            )
            raise ValueError(message)
        return choices[0]

    @property
    def scenario_identity(self) -> dict[str, str]:
        """Return the verified manifest and route IDs, if available."""
        return self._scenario_identity.copy()

    def _parse_reset_options(self, options: dict[str, Any]) -> tuple[
        tuple[Transformation | None, ...],
        tuple[Transformation, ...],
        tuple[EpisodeSettings | None, ...] | None,
    ]:
        if "scenario_manifest_sha256" in options:
            manifest = options["scenario_manifest_sha256"]
            if (
                not isinstance(manifest, str)
                or manifest != self._scenario_identity.get("manifest_sha256")
            ):
                message = (
                    "The Engine in Gym mode does not match the "
                    "scenario manifest."
                )
                raise ValueError(message)
        if "poses" in options and "pose_choices" in options:
            message = "Choose either 'poses' or 'pose_choices', not both."
            raise ValueError(message)
        raw = options.get("poses", (None,) * self.num_envs)
        choices = options.get("pose_choices", ())
        if (
            not isinstance(raw, Sequence) or isinstance(raw, (str, bytes))
            or len(raw) != self.num_envs
        ):
            message = "Supply one reset pose or None per environment."
            raise ValueError(message)
        if "pose_choices" in options and (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes)) or not choices
        ):
            message = "Supply a nonempty sequence of reset pose choices."
            raise ValueError(message)
        poses = tuple(
            _reset_pose_from_option(value) if value is not None else None
            for value in raw
        )
        candidates = tuple(_reset_pose_from_option(value) for value in choices)
        raw_replay = options.get("episode_settings")
        replay = None
        if raw_replay is not None:
            if (
                not isinstance(raw_replay, Sequence)
                or isinstance(raw_replay, (str, bytes))
                or len(raw_replay) != self.num_envs
            ):
                message = "Supply episode settings or None per environment."
                raise ValueError(message)
            replay = tuple(
                EpisodeSettings.model_validate(value)
                if value is not None else None
                for value in raw_replay
            )
        return poses, candidates, replay

    @override
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.uint8], dict[str, Any]]:
        """Reset environments to authored, explicit, or sampled starts.

        `poses` supplies one pose or None per slot for this reset only.
        Alternatively, `pose_choices` supplies a nonempty set of valid
        starts to sample on reset and autoreset. Pose formats and
        coordinates match the scalar environment.
        Use ``episode_settings`` to replay settings for this reset only.
        A None entry uses the configured sampler for that slot.
        Supply ``scenario_manifest_sha256`` to verify a recorded map.
        """
        self._check_available()
        poses, candidates, replay = self._parse_reset_options(options or {})
        if self._session is None:
            self._failed = True
            self._bridge.start()
            self._observe()
            self._failed = False
        for requested, reading in zip(poses, self._readings, strict=True):
            _require_reset_pose_frame(requested, reading.pose.source)
        frames = {reading.pose.source for reading in self._readings}
        if any(
            pose.source is not None and frames != {pose.source}
            for pose in candidates
        ):
            message = "Pose choices must use the frame of every environment."
            raise ValueError(message)
        super().reset(seed=seed)
        run_seed = self.np_random_seed
        if run_seed is None:
            message = "Gymnasium did not initialize the reset seed."
            raise RuntimeError(message)
        self._run_seed = run_seed
        if seed is not None:
            self._episode_indices[:] = [-1] * self.num_envs
        self._choices = candidates
        if candidates and (seed is not None or not self._rngs):
            sequence = np.random.SeedSequence(
                [run_seed, self._port],
            )
            self._rngs = tuple(
                np.random.default_rng(child)
                for child in sequence.spawn(self.num_envs)
            )
        elif seed is not None:
            self._rngs = ()
        reset = np.ones(self.num_envs, dtype=np.bool_)
        settings = self._prepare_episodes(reset, replay)
        self._failed = True
        observation = self._advance(
            np.zeros(self.action_space.shape, dtype=np.float32),
            reset,
            self._sample_poses(reset) if candidates else poses,
            settings,
        )
        self._elapsed.fill(0)
        self._done[:] = False
        self._has_reset = True
        records = self._finish_episodes(reset, settings)
        images = self._policy_observations(observation, reset)
        self._failed = False
        return images, self._info(reset, records)

    @override
    def step(
        self, actions: NDArray[np.float32],
    ) -> tuple[
        NDArray[np.uint8], NDArray[np.float32], NDArray[np.bool_],
        NDArray[np.bool_], dict[str, Any],
    ]:
        """Step environments and report their signed lane displacement.

        Lane progress is NaN on reset-only or off-road rows.
        """
        self._check_available()
        if not self._has_reset:
            message = "Call reset() before stepping the vector environment."
            raise ResetNeeded(message)
        values = np.asarray(actions, dtype=np.float32)
        if (
            values.shape != self.action_space.shape
            or not np.isfinite(values).all()
        ):
            message = "Expected two finite motor values per environment."
            raise ValueError(message)
        reset, previous = self._done, self._readings
        settings = self._prepare_episodes(reset)
        self._failed = True
        observation = self._advance(
            np.clip(values, -1, 1), reset, self._sample_poses(reset), settings,
        )
        self._elapsed[reset] = 0
        self._elapsed[~reset] += 1
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=np.bool_)
        progress = np.full(self.num_envs, np.nan, dtype=np.float64)
        for slot in np.flatnonzero(~reset):
            rewards[slot], terminated[slot], distance = _lane_reward(
                self._lanes[slot], self._readings[slot].lane_pose(),
                previous[slot].lane_pose(), step_seconds=self._step_seconds,
            )
            if distance is not None:
                progress[slot] = distance
        if not np.isfinite(rewards).all():
            message = "Duckiematrix returned a non-finite reward."
            raise ValueError(message)
        truncated = (self._elapsed >= self._max_episode_steps) & ~terminated
        self._done = terminated | truncated
        records = self._finish_episodes(reset, settings)
        images = self._policy_observations(observation, reset)
        self._failed = False
        info = self._info(reset, records)
        info["lane_progress_m"] = progress
        return images, rewards, terminated, truncated, info

    @override
    def close_extras(self, **_kwargs: Any) -> None:
        """Release the bridge without stopping the Engine."""
        self._bridge.stop()
