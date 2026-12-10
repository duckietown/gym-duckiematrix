"""Multi-entity Duckiematrix gym environment."""

__all__ = ["GymEnvironment"]

import logging
import math
import time
from collections.abc import Callable
from threading import Lock
from typing import Any

from duckietown.sdk.middleware.base import WorldInput, WorldOutput
from duckietown.sdk.middleware.dtps.components import (
    DTPSWorldInput,
    DTPSWorldOutput,
)
from duckietown.sdk.middleware.timing_profiler import TimingProfiler
from duckietown.sdk.robots import (
    EnvironmentInfo,
    discover_entities,
    discover_environments,
)
from duckietown.sdk.robots.duckiebot import DB21M
from duckietown.sdk.robots.duckiebot.generic import GenericDuckiebot
from duckietown.sdk.robots.generic_vehicle import GenericVehicle
from duckietown_messages.simulation import WorldEntityOutput

from gym_duckiematrix.utils import world_entity_output_to_native

_ENGINE_HOST = "127.0.0.1"
_ENGINE_PORT = 7501
_DIFFERENTIAL_DRIVE_ACTION_SIZE = 2
_GYM_WORLD_TOPIC_NAME = "gym"

_logger = logging.getLogger(__name__)


class GymEnvironment:
    """Multi-entity gym environment backed by the Duckiematrix engine.

    Gym mode is driven by one global ``robot/gym/in`` stream and one
    global ``robot/gym/out`` stream for the full simulation session.
    Each world message contains per-entity payloads under
    ``entities``; no individual vehicle owns the gym transport.

    Example usage::

        env = GymEnvironment()

        def on_step(world_input: dict) -> None:
            actions = {name: (0.5, 0.5) for name in env.vehicle_names}
            env.step(actions)

        env.attach(on_step)
        env.start()
        # ... wait ...
        env.stop()
    """

    _active_callback_output_published: bool
    _active_callback_session_id: int | None
    _active_callback_started_at_ms: float | None
    _active_callback_step_started: bool
    _all_names: list[str]
    _callback: Callable[[dict[str, Any]], None] | None
    _environments: tuple[EnvironmentInfo, ...]
    _last_completed_session_id: int | None
    _lock = Lock()
    _profiler: TimingProfiler
    _static_names: list[str]
    _vehicle_names: list[str]
    _vehicles: dict[str, GenericVehicle]
    _world_input: WorldInput
    _world_output: WorldOutput

    def __init__(
        self,
        host: str = _ENGINE_HOST,
        port: int = _ENGINE_PORT,
        vehicle_cls: type[GenericVehicle] = DB21M,
        *,
        shm_path: str | None = None,
    ) -> None:
        """Initialise the gym environment.

        Args:
            host: Engine host address. Defaults to ``"127.0.0.1"``.
            port: Engine DTPS port. Defaults to ``7501``.
            vehicle_cls: Class to instantiate for each discovered
                vehicle. Must be a subclass of
                :py:class:`GenericVehicle`. Defaults to
                :py:class:`DB21M`.
            shm_path: Explicit shared-memory base path. None selects
                network DTPS regardless of shell environment variables.

        """
        if shm_path is not None and not shm_path.strip():
            message = "shm_path must be nonempty or None."
            raise ValueError(message)
        if not issubclass(vehicle_cls, GenericVehicle):
            message = (
                "vehicle_cls must be a subclass of GenericVehicle, got "
                f"{vehicle_cls!r}"
            )
            raise TypeError(message)
        environments, vehicle_names, static_names = self._discover(host, port)
        self._environments = environments
        self._vehicle_names = vehicle_names
        self._static_names = static_names
        self._all_names = vehicle_names + static_names

        self._vehicles = {
            name: vehicle_cls(
                name,
                simulated=True,
                gym_mode=True,
                host=host,
                port=port,
            )
            for name in vehicle_names
        }
        self._lock = Lock()
        self._last_completed_session_id = None
        self._callback = None
        self._world_input = self._make_world_input(host, port, shm_path)
        self._world_output = self._make_world_output(host, port, shm_path)
        _logger.info("Gym transport: %s", shm_path or f"DTPS {host}:{port}")
        self._profiler = TimingProfiler("Gym Profiling Information")
        self._clear_active_callback()

    @staticmethod
    def _discover(
        host: str, port: int,
    ) -> tuple[tuple[EnvironmentInfo, ...], list[str], list[str]]:
        _max_attempts = 30
        _delay = 2
        for _attempt in range(1, _max_attempts + 1):
            try:
                vehicle_names, static_names = discover_entities(host, port)
                environments = discover_environments(host, port)
            except OSError:
                if _attempt == _max_attempts:
                    raise
                _logger.info(
                    "Engine not ready yet (attempt %d/%d), retrying in %.0fs "
                    "...",
                    _attempt,
                    _max_attempts,
                    _delay,
                )
                time.sleep(_delay)
                continue
            expected_vehicles = {
                key for environment in environments
                for key in environment.vehicle_keys
            }
            ready = GymEnvironment._validate_discovery(
                environments, vehicle_names, expected_vehicles,
            )
            if vehicle_names and ready:
                if environments:
                    vehicle_names = [
                        key for environment in environments
                        for key in environment.vehicle_keys
                    ]
                return environments, vehicle_names, static_names
            if _attempt < _max_attempts:
                _logger.info(
                    "Engine reachable but not all vehicles registered yet "
                    "(attempt %d/%d), retrying in %.0fs ...",
                    _attempt,
                    _max_attempts,
                    _delay,
                )
                time.sleep(_delay)
        if environments:
            message = (
                "Timed out waiting for all vehicles in the "
                "environment manifest."
            )
            raise TimeoutError(message)
        return environments, vehicle_names, static_names

    @staticmethod
    def _validate_discovery(
        environments: tuple[EnvironmentInfo, ...],
        vehicle_names: list[str],
        expected_vehicles: set[str],
    ) -> bool:
        if not environments and any(
            name.startswith("environment_") for name in vehicle_names
        ):
            message = (
                "Environment-prefixed vehicle names require "
                "map/environments metadata. "
                "Rebuild the Engine before connecting."
            )
            raise ValueError(message)
        if environments and set(vehicle_names) - expected_vehicles:
            message = (
                "Discovered vehicles disagree with the environment manifest."
            )
            raise ValueError(message)
        return not environments or set(vehicle_names) == expected_vehicles

    @staticmethod
    def _make_world_input(
        host: str, port: int, shm_base: str | None,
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
        host: str, port: int, shm_base: str | None,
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

    @property
    def environments(self) -> tuple[EnvironmentInfo, ...]:
        """Ordered environment mappings, or empty for a legacy run."""
        return self._environments

    @property
    def vehicles(self) -> dict[str, GenericVehicle]:
        """SDK vehicles for building commands without extra streams."""
        return dict(self._vehicles)

    @property
    def vehicle_names(self) -> list[str]:
        """Names of all vehicle (non-static) entities."""
        return list(self._vehicle_names)

    @property
    def duckiebot_names(self) -> list[str]:
        """Names of all Duckiebot entities."""
        return [
            name
            for name, v in self._vehicles.items()
            if isinstance(v, GenericDuckiebot)
        ]

    @property
    def static_names(self) -> list[str]:
        """Names of all static entities (watchtowers, etc.)."""
        return list(self._static_names)

    def enable_profiling(self, *, status: bool = True) -> None:
        """Enable or disable host-side gym profiling."""
        self._profiler.enable(status=status)
        for component in (self._world_input, self._world_output):
            enable_profiling = getattr(component, "enable_profiling", None)
            if callable(enable_profiling):
                enable_profiling(status=status)

    def print_profiling(self, logger: logging.Logger | None = None) -> None:
        """Log host-side gym profiling information."""
        active_logger = logger or _logger
        for component in (self._world_input, self._world_output):
            print_profiling = getattr(component, "print_profiling", None)
            if callable(print_profiling):
                print_profiling(active_logger)
        self._profiler.log(active_logger)

    def attach(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Attach a callback that fires once per simulation cycle.

        The callback receives the raw global ``WorldInput`` dictionary
        for the session. Per-entity data is available under the
        ``entities`` key. Duplicate or stale sessions are dropped
        before the callback fires.

        Args:
            callback: Called with combined world-input data each cycle.

        """
        self._callback = callback
        self._world_input.attach(self._world_input_callback)

    def observe(self, *, timeout: float) -> dict[str, Any]:
        """Read the next observation without a step callback."""
        if self._callback is not None or not self._world_input.has_started:
            message = (
                "Synchronous Gym reads require a started bridge "
                "without a callback."
            )
            raise RuntimeError(message)
        if not math.isfinite(timeout) or timeout <= 0:
            message = "Observation timeout must be finite and positive."
            raise ValueError(message)
        observation = self._world_input.get(block=True, timeout=timeout)
        if observation is None:
            message = "Timed out waiting for the next Gym observation."
            raise TimeoutError(message)
        if (
            not isinstance(observation, dict)
            or self._get_session_id(observation) is None
        ):
            message = "WorldInput requires an integer session_id."
            raise ValueError(message)
        entities = observation.get("entities")
        if not isinstance(entities, dict) or any(
            not isinstance(entities.get(name), dict)
            for name in self._vehicle_names
        ):
            message = "WorldInput is missing one or more expected vehicles."
            raise ValueError(message)
        return observation

    def step(self, actions: dict[str, tuple[float, float]]) -> None:
        """Publish one global world-output message.

        Only discovered vehicles accept commands; static entities are
        ignored if included in *actions*. This method currently assumes
        differential-drive tuples of ``(left_pwm, right_pwm)``.
        Within a callback, this answers that callback's session.
        Other calls use the latest input session.

        Args:
            actions: Mapping of vehicle name ->
                ``(left_pwm, right_pwm)``.

        """
        commands = {}
        for name, action in actions.items():
            vehicle = self._vehicles.get(name)
            if vehicle is None:
                continue
            if (
                not isinstance(action, tuple)
                or len(action) != _DIFFERENTIAL_DRIVE_ACTION_SIZE
            ):
                message = (
                    "GymEnvironment.step expects each action to be a "
                    "(left_pwm, right_pwm) tuple."
                )
                raise TypeError(message)
            commands[name] = vehicle.make_world_entity_output(
                left_pwm=action[0], right_pwm=action[1],
            )
        self.step_commands(commands)

    def _validate_commands(
        self, commands: dict[str, WorldEntityOutput],
    ) -> None:
        unknown = set(commands) - set(self._vehicles)
        if unknown:
            message = f"Unknown vehicle commands: {sorted(unknown)!r}."
            raise ValueError(message)
        if self._environments and set(commands) != set(self._vehicle_names):
            message = "Supply commands for every vehicle in the manifest."
            raise ValueError(message)
        for command in commands.values():
            if not isinstance(command, WorldEntityOutput):
                message = "step_commands requires WorldEntityOutput values."
                raise TypeError(message)
            pwm = command.differential_pwm
            if pwm is not None and not (
                math.isfinite(pwm.left) and math.isfinite(pwm.right)
            ):
                message = "Motor commands must be finite."
                raise ValueError(message)

    def step_commands(
        self,
        commands: dict[str, WorldEntityOutput],
        *,
        expected_session_id: int | None = None,
    ) -> None:
        """Publish vehicle commands and reset flags in one batch.

        With an environment manifest, include a command for each
        advertised vehicle.
        Synchronous clients can bind a command to the session read
        by observe(). Reset flags retain current Engine behavior.
        """
        self._validate_commands(commands)
        with self._profiler.profile("[gym]:step/total"):
            session_id = self._active_callback_session_id
            if session_id is None:
                session_id = self._world_input.current_session_id
            if session_id is None:
                message = (
                    "Cannot publish WorldOutput before receiving a WorldInput "
                    "with a session_id."
                )
                raise RuntimeError(message)
            if (
                expected_session_id is not None
                and session_id != expected_session_id
            ):
                message = (
                    f"Cannot answer session {expected_session_id}: "
                    f"the bridge is now at {session_id}."
                )
                raise RuntimeError(message)
            callback_started_at_ms = self._active_callback_started_at_ms
            if (
                self._active_callback_session_id == session_id
                and callback_started_at_ms is not None
                and not self._active_callback_step_started
            ):
                self._active_callback_step_started = True
                duration_ms = max(
                    0.0,
                    time.perf_counter() * 1000 - callback_started_at_ms,
                )
                self._profiler.observe(
                    "[gym]:world-input-callback/to-step",
                    duration_ms,
                )
            with self._profiler.profile("[gym]:step/build-world-output"):
                world_output: dict[str, Any] = {
                    "session_id": session_id, "entities": {},
                }
                entities = world_output["entities"]
                for name, entity_output in commands.items():
                    entities[name] = world_entity_output_to_native(
                        entity_output,
                    )
            with self._profiler.profile("[gym]:step/publish-world-output"):
                self._world_output.publish(world_output)
            callback_started_at_ms = self._active_callback_started_at_ms
            if (
                self._active_callback_session_id == session_id
                and callback_started_at_ms is not None
                and not self._active_callback_output_published
            ):
                self._active_callback_output_published = True
                duration_ms = max(
                    0.0,
                    time.perf_counter() * 1000 - callback_started_at_ms,
                )
                self._profiler.observe(
                    "[gym]:world-input-callback/to-world-output-published",
                    duration_ms,
                )

    def start(self) -> None:
        """Start the global gym world-input/world-output bridge."""
        self._world_output.start()
        with self._lock:
            self._last_completed_session_id = None
            self._clear_active_callback()
        try:
            self._world_input.start()
        except Exception as startup_error:
            try:
                self.stop()
            except BaseException as cleanup_error:
                message = "Gym environment startup and rollback failed."
                raise BaseExceptionGroup(
                    message,
                    [startup_error, cleanup_error],
                ) from cleanup_error
            raise

    def stop(self) -> None:
        """Stop the global gym world-input/world-output bridge."""
        cleanup_errors: list[BaseException] = []
        for component in (self._world_input, self._world_output):
            if not component.has_started:
                continue
            try:
                component.stop()
            except BaseException as cleanup_error:
                _logger.exception("Failed to stop a Gym world component.")
                cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            message = "Gym environment shutdown failed."
            raise BaseExceptionGroup(message, cleanup_errors)

    @staticmethod
    def _get_session_id(world_input: dict[str, Any]) -> int | None:
        session_id = world_input.get("session_id")
        return session_id if type(session_id) is int else None

    def _clear_active_callback(self) -> None:
        self._active_callback_session_id = None
        self._active_callback_started_at_ms = None
        self._active_callback_step_started = False
        self._active_callback_output_published = False

    def _world_input_callback(self, world_input: dict[str, Any]) -> None:
        session_id = self._get_session_id(world_input)
        if session_id is None:
            message = "WorldInput is missing the required session_id field."
            raise ValueError(message)
        callback_started_at_ms = time.perf_counter() * 1000
        with self._lock:
            if (
                self._last_completed_session_id is not None
                and session_id <= self._last_completed_session_id
            ):
                _logger.debug(
                    "Dropping stale gym WorldInput in session %d; last "
                    "completed session is %d.",
                    session_id,
                    self._last_completed_session_id,
                )
                return
            if self._environments:
                entities = world_input.get("entities")
                if not isinstance(entities, dict) or any(
                    not isinstance(entities.get(name), dict)
                    for name in self._vehicle_names
                ):
                    message = (
                        "WorldInput is missing advertised vehicles."
                    )
                    raise ValueError(message)
            self._last_completed_session_id = session_id
            callback = self._callback
            if callback is not None:
                self._active_callback_session_id = session_id
                self._active_callback_started_at_ms = callback_started_at_ms
                self._active_callback_step_started = False
                self._active_callback_output_published = False
        if callback is not None:
            try:
                callback(world_input)
            finally:
                duration_ms = max(
                    0.0,
                    time.perf_counter() * 1000 - callback_started_at_ms,
                )
                self._profiler.observe(
                    "[gym]:world-input-callback/total",
                    duration_ms,
                )
                with self._lock:
                    if self._active_callback_session_id == session_id:
                        self._clear_active_callback()
