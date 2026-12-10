# pyright: reportMissingTypeStubs=false

"""Duckiematrix DB21J environment."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping
from importlib import import_module
from sys import float_info
from typing import TYPE_CHECKING, Any

import numpy as np
from dtps_http.exceptions import NoSuchTopic
from duckietown.sdk.middleware.dtps.base import DTPS
from duckietown.sdk.middleware.dtps.components import (
    DTPSWorldInput,
    DTPSWorldOutput,
)
from duckietown.sdk.robots import discover_environments
from duckietown.sdk.robots.duckiebot import DB21J
from duckietown.sdk.utils.jpeg import JPEG
from duckietown.sdk.utils.lane_position import (
    LanePositionCalculator,
    MapInterpreter,
)
from duckietown_messages.geometry_3d import (
    Position,
    Quaternion,
    Transformation,
)
from gymnasium import Env, spaces

from gym_duckiematrix._observation_delay import (
    FrameDelay,
)
from gym_duckiematrix._observation_delay import (
    observation_delay_steps as _validate_delay,
)
from gym_duckiematrix.utils import (
    quaternion_to_euler_angles,
    require_next_gym_session,
    world_entity_output_to_native,
)

if TYPE_CHECKING:
    from types import ModuleType

    from duckietown.sdk.middleware.base import WorldInput, WorldOutput
    from duckietown.sdk.robots.generic_vehicle import GenericVehicle
    from matplotlib.figure import Figure
    from matplotlib.image import AxesImage

_ENGINE_HOST = "127.0.0.1"
_ENGINE_PORT = 7501
_GYM_WORLD_TOPIC_NAME = "gym"
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
_ACTION_SIZE = 2
_PWM_SCALE = 0.4
_OFF_ROAD_PENALTY = -10.0
_logger = logging.getLogger(__name__)

type _LanePose = dict[str, dict[str, float] | float]


def _validated_reset_pose(pose: Transformation) -> Transformation:
    """Return ``pose``, or raise if the engine cannot use it.

    A non-finite coordinate propagates into the engine's physics
    state, and an all-zero quaternion has no orientation: the engine
    divides by a zero norm, falls back to 1.0 and silently reads the
    identity rotation. Both are rejected here, where the caller can
    still see which option was wrong.
    """
    position = pose.position
    rotation = pose.rotation
    coordinates = (position.x, position.y, position.z)
    components = (rotation.w, rotation.x, rotation.y, rotation.z)
    if not all(math.isfinite(v) for v in (*coordinates, *components)):
        message = (
            "The 'pose' reset option must be finite; got position "
            f"{coordinates} and quaternion {components}."
        )
        raise ValueError(message)
    if not any(components):
        message = (
            "The 'pose' reset option must have a non-zero quaternion; "
            "got (0, 0, 0, 0), which has no orientation."
        )
        raise ValueError(message)
    return pose


def _reset_pose_from_option(pose: object) -> Transformation:
    """Parse a transformation, position/quaternion, or planar pose."""
    if isinstance(pose, Transformation):
        return _validated_reset_pose(pose)
    if isinstance(pose, Mapping):
        source = pose.get("source")
        if source is not None and not isinstance(source, str):
            message = "The 'pose' reset option source must be a frame name."
            raise ValueError(message)
        if "position" in pose:
            position = pose["position"]
            rotation = pose.get("rotation") or {"w": 1.0}
            return _validated_reset_pose(
                Transformation(
                    source=source,
                    position=Position(
                        x=float(position["x"]),
                        y=float(position["y"]),
                        z=float(position.get("z", 0.0)),
                    ),
                    rotation=Quaternion(
                        w=float(rotation.get("w", 1.0)),
                        x=float(rotation.get("x", 0.0)),
                        y=float(rotation.get("y", 0.0)),
                        z=float(rotation.get("z", 0.0)),
                    ),
                ),
            )
        if {"x", "y", "yaw"} <= pose.keys():
            x = float(pose["x"])
            y = float(pose["y"])
            z = float(pose.get("z", 0.0))
            yaw = float(pose["yaw"])
            if not all(math.isfinite(v) for v in (x, y, z, yaw)):
                message = (
                    "The 'pose' reset option must be finite; got "
                    f"x={x}, y={y}, z={z}, yaw={yaw}."
                )
                raise ValueError(message)
            half_yaw = 0.5 * yaw
            return _validated_reset_pose(
                Transformation(
                    source=source,
                    position=Position(x=x, y=y, z=z),
                    rotation=Quaternion(
                        w=math.cos(half_yaw),
                        x=0.0,
                        y=0.0,
                        z=math.sin(half_yaw),
                    ),
                ),
            )
    message = (
        "The 'pose' reset option must be a Transformation, a mapping "
        "with 'position' (and 'rotation'), or a mapping with 'x', 'y' "
        f"and 'yaw'; got {pose!r}."
    )
    raise ValueError(message)


def _require_reset_pose_frame(
    pose: Transformation | None, frame: str | None,
) -> None:
    if pose is not None and pose.source not in (None, frame):
        message = (
            f"Reset pose must use the Engine's reported frame {frame!r}, "
            f"not {pose.source!r}."
        )
        raise ValueError(message)


def _read_map_layers(
    vehicle: GenericVehicle, timeout: float,
) -> dict[str, dict]:
    layers = {}
    for name, component in (
        ("frames", vehicle.map_frames),
        ("tiles", vehicle.map_tiles),
        ("tile_info", vehicle.map_tile_info),
    ):
        layer = component.get(block=True, clean_up=True, timeout=timeout)
        if layer is None:
            message = f"Timed out waiting for map layer {name!r}."
            raise TimeoutError(message)
        layers[name] = layer
    return layers


def _read_step_seconds(host: str, port: int, timeout: float) -> float:
    connector = DTPS.get_connector(host, port)
    clock = connector.context.navigate("map", "delta_time")
    retry_interval = min(0.1, timeout / 10)

    async def read_message() -> object:
        while True:
            try:
                data = await clock.data_get()
            except NoSuchTopic:
                data = None
            if data is not None and data.content:
                return data.get_as_native_object()
            await asyncio.sleep(retry_interval)

    try:
        reading: object = connector.arun(
            read_message(), block=True, timeout=timeout,
        )
    except TimeoutError as error:
        message = (
            "Timed out waiting for Engine map/delta_time. "
            "Ensure the Engine is running in Gym mode."
        )
        raise TimeoutError(message) from error
    if not isinstance(reading, dict) or "data" not in reading:
        message = "Engine map/delta_time must contain a 'data' field."
        raise ValueError(message)
    seconds: object = reading["data"]
    if (
        not isinstance(seconds, (float, int)) or isinstance(seconds, bool)
        or not 0 < seconds <= float_info.max
    ):
        message = "Engine map/delta_time must be a positive, finite number."
        raise ValueError(message)
    return float(seconds)


def _lane_coordinates(pose: _LanePose) -> tuple[np.ndarray, float]:
    position, rotation = pose["position"], pose["rotation"]
    if not isinstance(position, dict) or not isinstance(rotation, dict):
        message = "Lane geometry requires position and rotation dictionaries."
        raise TypeError(message)
    # The lane calculator uses (x, up, y), with the opposite yaw sign.
    xyz = np.array([position[axis] for axis in "xzy"])
    _, _, yaw = quaternion_to_euler_angles(
        (rotation["w"], rotation["x"], rotation["y"], rotation["z"]),
    )
    return xyz, -yaw


def _lane_reward(
    calculator: LanePositionCalculator,
    pose: _LanePose,
    previous_pose: _LanePose,
    *,
    step_seconds: float,
    out_of_road_penalty: float = _OFF_ROAD_PENALTY,
) -> tuple[float, bool, float | None]:
    xyz, heading = _lane_coordinates(pose)
    previous_position = previous_pose["position"]
    if not isinstance(previous_position, dict):
        message = "Lane reward requires a previous position dictionary."
        raise TypeError(message)
    previous_xyz = np.array([previous_position[axis] for axis in "xzy"])
    point, tangent = calculator.closest_curve_point(xyz, heading)
    if point is None or tangent is None:
        return out_of_road_penalty, True, None
    progress = np.dot(xyz - previous_xyz, tangent)
    lane_speed = progress / step_seconds
    lateral_error = np.dot(xyz - point, np.cross((0, 1, 0), tangent))
    return float(lane_speed - 10 * abs(lateral_error)), False, float(progress)


class DuckiematrixDB21JEnv(Env):
    """Duckiematrix DB21J environment."""

    _entity_name: str
    _figure: Figure | None
    _frame_delay: FrameDelay | None = None
    _lane_position_calculator: LanePositionCalculator
    _map_interpreter: MapInterpreter
    _observation: np.ndarray | None
    _observation_received: bool
    _out_of_road_penalty = _OFF_ROAD_PENALTY
    _pose: _LanePose | None
    _pose_received: bool
    _pose_source: str | None
    _previous_pose: _LanePose | None
    _session_id: int | None
    _shutdown: bool
    _step_seconds: float
    _timeout: float
    _window: AxesImage | None
    _pyplot: ModuleType | None
    _world_input: WorldInput
    _world_output: WorldOutput
    action_space: spaces.Box
    observation_space: spaces.Box

    def __init__(  # noqa: PLR0913, PLR0915
        self,
        entity_name: str = "map_0/vehicle_0",
        out_of_road_penalty: float = _OFF_ROAD_PENALTY,
        *,
        timeout: float = 10.0,
        camera_width: int | np.integer[Any] = DEFAULT_CAMERA_WIDTH,
        camera_height: int | np.integer[Any] = DEFAULT_CAMERA_HEIGHT,
        render_mode: str | None = None,
        shm_path: str | None = None,
        host: str = _ENGINE_HOST,
        port: int = _ENGINE_PORT,
        observation_delay_steps: int = 0,
    ) -> None:
        """Duckiematrix DB21J environment.

        Args:
            entity_name (str, optional): The name of the entity.
            Defaults to `"map_0/vehicle_0"`.
            out_of_road_penalty (float, optional): The penalty for being
            out of the road. Defaults to `-10`.
            timeout: Positive deadline in seconds for each map layer,
                simulation step duration, and world-state wait.
                Defaults to 10 seconds.
            camera_width: Expected image width from the renderer.
            camera_height: Expected image height from the renderer.
            render_mode: ``human`` opens a window lazily; ``rgb_array``
                returns images from render(). Defaults to no window.
            shm_path: SHM base path; None selects network DTPS.
            host: Engine host for discovery, map and world transports.
            port: Engine DTPS port. Defaults to 7501.
            observation_delay_steps: Delay policy images by this many
                simulation steps. Zero preserves immediate observations.

        """
        if not math.isfinite(timeout) or timeout <= 0:
            message = "timeout must be finite and greater than zero."
            raise ValueError(message)
        for name, size in (
            ("camera_width", camera_width), ("camera_height", camera_height),
        ):
            if (
                not isinstance(size, (int, np.integer))
                or isinstance(size, bool)
                or size <= 0
            ):
                message = f"{name} must be a positive integer."
                raise ValueError(message)
        camera_width = int(camera_width)
        camera_height = int(camera_height)
        if render_mode not in (None, "human", "rgb_array"):
            message = "render_mode must be None, 'human', or 'rgb_array'."
            raise ValueError(message)
        if shm_path is not None and not shm_path.strip():
            message = "shm_path must be nonempty or None."
            raise ValueError(message)
        delay = _validate_delay(observation_delay_steps)
        self._frame_delay = FrameDelay(delay) if delay else None
        environments = discover_environments(host, port)
        if environments or entity_name.startswith("environment_"):
            message = (
                "The scalar environment cannot control an Engine with "
                "namespaced environments. "
                "Use one GymEnvironment for the complete global action batch."
            )
            raise ValueError(message)
        self.metadata = {"render_modes": ["human", "rgb_array"]}
        self.render_mode = render_mode
        self._timeout = timeout
        self._window = None
        self._figure = None
        self._pyplot = None
        self._shutdown = False
        self._entity_name = entity_name
        self._session_id = None
        self._observation = None
        self._observation_received = False
        self._pose, self._pose_source = None, None
        self._pose_received = False
        self.robot = DB21J(
            entity_name, simulated=True, gym_mode=True, host=host, port=port,
        )
        self._world_input = self._make_world_input(shm_path, host, port)
        self._world_output = self._make_world_output(shm_path, host, port)
        _logger.info(
            "Gym transport: %s",
            shm_path or f"DTPS {host}:{port}",
        )
        try:
            self._start_components()
            self.action_space = spaces.Box(-1, 1, (2,))
            self.observation_space = spaces.Box(
                0,
                255,
                (camera_height, camera_width, 3),
                np.uint8,
            )
            map_data = _read_map_layers(self.robot, self._timeout)
            self._step_seconds = _read_step_seconds(host, port, self._timeout)
            tile_map_key, _, _ = entity_name.rpartition("/")
            self._map_interpreter = MapInterpreter(
                map_data, tile_map_key=tile_map_key or "map_0",
            )
            self._lane_position_calculator = LanePositionCalculator(
                self._map_interpreter,
            )
        except BaseException:
            self.close()
            raise
        self._out_of_road_penalty = out_of_road_penalty
        self._previous_pose = None

    @staticmethod
    def _make_world_input(
        shm_base: str | None,
        host: str = _ENGINE_HOST, port: int = _ENGINE_PORT,
    ) -> WorldInput:
        shm_path = shm_base + ".world_input" if shm_base else None
        return DTPSWorldInput(
            host,
            port,
            _GYM_WORLD_TOPIC_NAME,
            "",
            path_prefix=("robot",),
            shm_path=shm_path,
            shm_only=shm_path is not None,
        )

    @staticmethod
    def _make_world_output(
        shm_base: str | None,
        host: str = _ENGINE_HOST, port: int = _ENGINE_PORT,
    ) -> WorldOutput:
        shm_path = shm_base + ".world_output" if shm_base else None
        return DTPSWorldOutput(
            host,
            port,
            _GYM_WORLD_TOPIC_NAME,
            "",
            path_prefix=("robot",),
            shm_path=shm_path,
            shm_only=shm_path is not None,
        )

    def _get_info(self) -> dict[str, Any]:
        if self._frame_delay is None:
            return {}
        return {"observation_age_steps": self._frame_delay.age}

    def _policy_observation(
        self, frame: np.ndarray, *, reset: bool = False,
    ) -> np.ndarray:
        if self._frame_delay is not None:
            return self._frame_delay.push(frame, reset=reset)
        return frame

    def _display_observation(self, observation: np.ndarray) -> np.ndarray:
        if self.render_mode != "human":
            return observation
        if self._window is None:
            self._pyplot = import_module("matplotlib.pyplot")
            figure, axes = self._pyplot.subplots()
            self._figure = figure
            axes.set_axis_off()
            self._window = axes.imshow(observation)
            figure.subplots_adjust(0, 0, 1, 1)
            self._pyplot.show(block=False)
        self._window.set_data(observation)
        if self._figure is not None:
            self._figure.canvas.draw_idle()
            self._figure.canvas.start_event_loop(0.00001)
        return observation

    def _get_reward(
        self,
        pose: _LanePose,
        previous_pose: _LanePose,
    ) -> tuple[float, bool]:
        reward, terminated, _ = _lane_reward(
            self._lane_position_calculator, pose, previous_pose,
            step_seconds=self._step_seconds,
            out_of_road_penalty=self._out_of_road_penalty,
        )
        return reward, terminated

    def _start_components(self) -> None:
        self.robot.map_frames.start()
        self.robot.map_tile_info.start()
        self.robot.map_tiles.start()
        self._world_output.start()
        self._world_input.start()

    @staticmethod
    def _normalize_binary_data(
        data: bytes | bytearray | memoryview | list[int] | None,
    ) -> bytes | None:
        if isinstance(data, bytes):
            return data
        if isinstance(data, bytearray):
            return bytes(data)
        if isinstance(data, memoryview):
            return data.tobytes()
        if isinstance(data, list):
            return bytes(data)
        return None

    @classmethod
    def _parse_observation(
        cls,
        entity_input: dict[str, Any],
    ) -> np.ndarray | None:
        compressed_image = entity_input.get("compressed_image")
        if not isinstance(compressed_image, dict):
            return None
        image_data = cls._normalize_binary_data(compressed_image.get("data"))
        if image_data is None:
            return None
        return JPEG.decode(image_data)

    @staticmethod
    def _parse_pose(
        entity_input: dict[str, Any],
    ) -> tuple[_LanePose, str | None] | None:
        pose = entity_input.get("pose")
        if not isinstance(pose, dict):
            return None
        header = pose.get("header")
        position = pose.get("position")
        rotation = pose.get("rotation")
        if not (
            isinstance(header, dict) and isinstance(position, dict)
            and isinstance(rotation, dict)
        ):
            return None
        source = pose.get("source")
        if source is not None and not isinstance(source, str):
            return None
        timestamp = header.get("timestamp")
        if not isinstance(timestamp, (int, float)):
            return None
        return {
            "timestamp": float(timestamp),
            "position": {
                "x": float(position.get("x", 0.0)),
                "y": float(position.get("y", 0.0)),
                "z": float(position.get("z", 0.0)),
            },
            "rotation": {
                "w": float(rotation.get("w", 1.0)),
                "x": float(rotation.get("x", 0.0)),
                "y": float(rotation.get("y", 0.0)),
                "z": float(rotation.get("z", 0.0)),
            },
        }, source

    def _consume_world_input(self, world_input: dict[str, Any]) -> bool:
        entities = world_input.get("entities")
        if not isinstance(entities, dict):
            return False
        entity_input = entities.get(self._entity_name)
        if not isinstance(entity_input, dict):
            return False
        observation = self._parse_observation(entity_input)
        pose_reading = self._parse_pose(entity_input)
        if observation is None or pose_reading is None:
            return False
        if observation.shape != self.observation_space.shape:
            message = (
                f"Camera image shape {observation.shape} does not match "
                f"observation_space {self.observation_space.shape}."
            )
            raise ValueError(message)
        session_id = world_input.get("session_id")
        if not isinstance(session_id, int):
            return False
        self._session_id = session_id
        self._observation = observation
        self._pose, self._pose_source = pose_reading
        self._observation_received = True
        self._pose_received = True
        return True

    def _wait_for_world_state(self) -> None:
        deadline = time.monotonic() + self._timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                message = "Timed out waiting for world state."
                raise TimeoutError(message)
            world_input = self._world_input.get(
                block=True,
                timeout=remaining,
            )
            if world_input is None:
                message = "Timed out waiting for world state."
                raise TimeoutError(message)
            if not isinstance(world_input, dict):
                message = "WorldInput must be a dictionary."
                raise TypeError(message)
            session_id = world_input.get("session_id")
            if not isinstance(session_id, int) or isinstance(session_id, bool):
                message = "WorldInput requires an integer session_id."
                raise TypeError(message)
            if self._session_id is not None and session_id <= self._session_id:
                continue
            require_next_gym_session(self._session_id, session_id)
            self._observation_received = False
            self._pose_received = False
            if self._consume_world_input(world_input):
                return
            message = (
                f"WorldInput session {session_id} has no complete image and "
                f"pose for {self._entity_name!r}."
            )
            raise ValueError(message)

    def _publish_world_output(
        self,
        left_pwm: float,
        right_pwm: float,
        *,
        reset_state: bool,
        reset_pose: Transformation | None = None,
    ) -> None:
        if self._session_id is None:
            self._wait_for_world_state()
        extra = {} if reset_pose is None else {"reset_pose": reset_pose}
        entity_output = self.robot.make_world_entity_output(
            left_pwm=left_pwm,
            right_pwm=right_pwm,
            reset_state=reset_state,
            **extra,
        )
        payload = world_entity_output_to_native(entity_output)
        self._world_output.publish(
            {
                "session_id": self._session_id,
                "entities": {self._entity_name: payload},
            },
        )

    def _get_current_observation(self) -> np.ndarray:
        if self._observation is None:
            return np.ndarray(())
        return self._observation[:, :, [2, 1, 0]]

    def render(self) -> np.ndarray | None:
        """Render the latest image using the selected mode."""
        if self.render_mode is None or self._observation is None:
            return None
        observation = self._get_current_observation()
        return self._display_observation(observation)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment and return the initial observation.

        Args:
            seed: Optional RNG seed (passed to super). Not used
                directly by this implementation.
            options: Set ``options["pose"]`` to a Transformation, a
                position/quaternion mapping, or an ``x``, ``y``, ``yaw``
                mapping (optional ``z``). Any ``source`` must match
                the Engine's reported frame. Yaw is in radians.

        Returns:
            A ``(observation, info)`` tuple.

        """
        super().reset(seed=seed, options=options)
        reset_pose = None
        if options and options.get("pose") is not None:
            reset_pose = _reset_pose_from_option(options["pose"])
        if self._session_id is None:
            self._wait_for_world_state()
        _require_reset_pose_frame(reset_pose, self._pose_source)
        self._publish_world_output(
            0.0,
            0.0,
            reset_state=True,
            reset_pose=reset_pose,
        )
        self._wait_for_world_state()
        if self._observation is None or self._pose is None:
            return np.ndarray(()), {}
        self._previous_pose = self._pose
        observation = self._policy_observation(
            self._get_current_observation(), reset=True,
        )
        return observation, self._get_info()

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Perform one environment step.

        Args:
            action: A 2-element array ``[left, right]`` in the range
                ``[-1, 1]``.

        Returns:
            A ``(observation, reward, terminated, truncated, info)``
            tuple.

        """
        values = np.asarray(action, dtype=np.float64)
        finite = np.isfinite(values)
        if values.shape != (_ACTION_SIZE,) or not finite.all():
            message = "action must contain two finite motor values."
            raise ValueError(message)
        clipped = np.clip(values, -1, 1)
        left = _PWM_SCALE * clipped[0]
        right = _PWM_SCALE * clipped[1]
        self._publish_world_output(
            float(left),
            float(right),
            reset_state=False,
        )
        self._wait_for_world_state()
        if self._observation is None or self._pose is None:
            return np.ndarray(()), 0, False, False, {}
        if self._previous_pose is None:
            self._previous_pose = self._pose
            observation = self._policy_observation(
                self._get_current_observation(), reset=True,
            )
            info = self._get_info()
            return observation, 0, False, False, info
        reward, terminated = self._get_reward(self._pose, self._previous_pose)
        self._previous_pose = self._pose
        frame = self._display_observation(self._get_current_observation())
        observation = self._policy_observation(frame)
        info = self._get_info()
        return observation, reward, terminated, False, info

    def close(self) -> None:
        """Release robot components and the matplotlib window."""
        if self._shutdown:
            return
        self._shutdown = True
        for component in (
            self._world_input,
            self._world_output,
            self.robot.map_frames,
            self.robot.map_tile_info,
            self.robot.map_tiles,
        ):
            if component.has_started:
                component.stop()
        if self._pyplot is not None and self._figure is not None:
            self._pyplot.close(self._figure)
