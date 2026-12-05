"""The camera lane-following task across one Engine's replicas."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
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
from gym_duckiematrix.gym_environment import GymEnvironment
from gym_duckiematrix.utils import require_next_gym_session

if TYPE_CHECKING:
    from gym_duckiematrix.db21j_env import _LanePose

_CAMERA_SHAPE = (DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, 3)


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

    On NEXT_STEP, a finished replica resets with zero wheel PWM while
    the remaining replicas step. Its reset observation is the start of
    the next episode, not an action transition (`info["reset_mask"]`).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7501,
        *,
        max_episode_steps: int | np.integer[Any] = 128,
        timeout: float = 10.0,
    ) -> None:
        """Discover a Gym Engine with one Duckiebot per replica."""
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
        self._bridge = GymEnvironment(host, port, vehicle_cls=DB21J)
        self.vehicle_names = tuple(self._bridge.vehicle_names)
        self.num_envs = len(self.vehicle_names)
        replicas = self._bridge.environments
        if (
            any(len(replica.vehicle_keys) != 1 for replica in replicas)
            if replicas else self.num_envs != 1
        ):
            message = "Expected one Duckiebot per replica or one legacy bot."
            raise ValueError(message)
        vehicles = self._bridge.vehicles
        self._vehicles = tuple(vehicles[name] for name in self.vehicle_names)
        layers = _read_map_layers(self._vehicles[0], timeout)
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

    def _observe(self) -> NDArray[np.uint8]:
        message = self._bridge.observe(timeout=self._timeout)
        session: int = message["session_id"]
        require_next_gym_session(self._session, session)
        frames, readings = [], []
        for index, name in enumerate(self.vehicle_names):
            frame, reading = _read_vehicle(message["entities"][name], name)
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
    ) -> NDArray[np.uint8]:
        commands = {
            name: vehicle.make_world_entity_output(
                left_pwm=0.0 if resetting else float(left),
                right_pwm=0.0 if resetting else float(right),
                reset_state=bool(resetting),
                reset_pose=pose,
            )
            for name, vehicle, (left, right), resetting, pose in zip(
                self.vehicle_names, self._vehicles, actions * _PWM_SCALE,
                reset, poses, strict=True,
            )
        }
        self._bridge.step_commands(commands, expected_session_id=self._session)
        observation = self._observe()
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

    def _info(self, reset: NDArray[np.bool_]) -> dict[str, Any]:
        return {
            "reset_mask": reset.copy(),
            "pose": np.array([
                _pose_values(item.pose) for item in self._readings
            ]),
        }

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

    @override
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.uint8], dict[str, Any]]:
        """Reset all replicas to authored, explicit, or sampled starts.

        `poses` supplies one pose or None per slot for this reset only.
        Alternatively, `pose_choices` supplies a nonempty set of valid
        starts to sample on reset and autoreset. Pose formats and
        coordinates match the scalar environment.
        """
        self._check_available()
        options = options or {}
        if "poses" in options and "pose_choices" in options:
            message = "Choose either 'poses' or 'pose_choices', not both."
            raise ValueError(message)
        raw = options.get("poses", (None,) * self.num_envs)
        choices = options.get("pose_choices", ())
        if (
            not isinstance(raw, Sequence) or isinstance(raw, (str, bytes))
            or len(raw) != self.num_envs
        ):
            message = "Supply one reset pose or None per replica."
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
            message = "Pose choices must use the frame of every replica."
            raise ValueError(message)
        super().reset(seed=seed)
        self._choices = candidates
        if candidates and (seed is not None or not self._rngs):
            sequence = np.random.SeedSequence(
                [self.np_random_seed, self._port],
            )
            self._rngs = tuple(
                np.random.default_rng(child)
                for child in sequence.spawn(self.num_envs)
            )
        elif seed is not None:
            self._rngs = ()
        reset = np.ones(self.num_envs, dtype=np.bool_)
        self._failed = True
        observation = self._advance(
            np.zeros(self.action_space.shape, dtype=np.float32),
            reset,
            self._sample_poses(reset) if candidates else poses,
        )
        self._elapsed.fill(0)
        self._done[:] = False
        self._has_reset = True
        self._failed = False
        return observation, self._info(reset)

    @override
    def step(
        self, actions: NDArray[np.float32],
    ) -> tuple[
        NDArray[np.uint8], NDArray[np.float32], NDArray[np.bool_],
        NDArray[np.bool_], dict[str, Any],
    ]:
        """Send a full action/reset batch and wait for fresh input."""
        self._check_available()
        if not self._has_reset:
            message = "Call reset() before stepping the vector environment."
            raise ResetNeeded(message)
        values = np.asarray(actions, dtype=np.float32)
        if (
            values.shape != self.action_space.shape
            or not np.isfinite(values).all()
        ):
            message = "Expected two finite motor values per replica."
            raise ValueError(message)
        reset, previous = self._done, self._readings
        self._failed = True
        observation = self._advance(
            np.clip(values, -1, 1), reset, self._sample_poses(reset),
        )
        self._elapsed[reset] = 0
        self._elapsed[~reset] += 1
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=np.bool_)
        for slot in np.flatnonzero(~reset):
            rewards[slot], terminated[slot] = _lane_reward(
                self._lanes[slot], self._readings[slot].lane_pose(),
                previous[slot].lane_pose(), step_seconds=self._step_seconds,
            )
        if not np.isfinite(rewards).all():
            message = "Duckiematrix returned a non-finite reward."
            raise ValueError(message)
        truncated = (self._elapsed >= self._max_episode_steps) & ~terminated
        self._done = terminated | truncated
        self._failed = False
        return observation, rewards, terminated, truncated, self._info(reset)

    @override
    def close_extras(self, **_kwargs: Any) -> None:
        """Release the bridge without stopping the Engine."""
        self._bridge.stop()
