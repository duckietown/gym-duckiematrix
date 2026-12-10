# Copyright (c) 2026 Duckietown contributors

"""Delay policy images by simulation steps, not wall-clock time."""

from collections import deque
from random import Random
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from gym_duckiematrix.episode import FrameDeliverySettings


def observation_delay_steps(value: int | np.integer) -> int:
    """Check the requested delay before connecting to an Engine."""
    message = "observation_delay_steps must be a nonnegative integer."
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < 0
    ):
        raise ValueError(message)
    return int(value)


class FrameDelay:
    """Own the history of one episode in one slot."""

    def __init__(self, steps: int) -> None:
        """Use up to this many earlier steps when they are available."""
        self._steps = steps
        self._frames: deque[tuple[NDArray[np.uint8], float | None]] = deque()
        self.timestamp: float | None = None

    @property
    def age(self) -> int:
        """Return the actual age, including during episode warm-up."""
        return max(0, len(self._frames) - 1)

    def push(
        self,
        frame: NDArray[np.uint8],
        *,
        reset: bool = False,
        timestamp: float | None = None,
    ) -> NDArray[np.uint8]:
        """Return the delayed image, or this episode's initial image."""
        if self._steps == 0:
            self.timestamp = timestamp
            return frame
        if reset:
            self._frames.clear()
        self._frames.append((frame.copy(), timestamp))
        if len(self._frames) - 1 > self._steps:
            self._frames.popleft()
        image, self.timestamp = self._frames[0]
        return image.copy()


class _Capture(NamedTuple):
    source_step: int
    delivery_step: int
    frame: NDArray[np.uint8]
    timestamp: float | None


class FrameDelivery:
    """Thin, jitter, and delay images without changing Gym ticks."""

    def __init__(self, settings: "FrameDeliverySettings", delay: int) -> None:
        """Schedule delivery latency and frame drops independently."""
        self._settings = settings
        self._delay = delay
        self._pending: list[_Capture] = []
        self._latest: _Capture | None = None
        self._step = 0
        self._drops = 0

    @property
    def age(self) -> int:
        """Return simulation ticks since the delivered image."""
        return self._step - self._latest.source_step if self._latest else 0

    @property
    def timestamp(self) -> float | None:
        """Return the delivered frame's original timestamp."""
        return self._latest.timestamp if self._latest else None

    def push(
        self,
        frame: NDArray[np.uint8],
        *,
        reset: bool = False,
        timestamp: float | None = None,
    ) -> NDArray[np.uint8]:
        """Deliver the newest eligible capture, not a late arrival."""
        settings = self._settings
        if reset:
            self._step = self._drops = 0
            self._drop_rng = Random(f"drops:{settings.seed}")  # noqa: S311
            self._jitter_rng = Random(f"jitter:{settings.seed}")  # noqa: S311
            self._pending.clear()
            self._latest = _Capture(0, 0, frame.copy(), timestamp)
            return frame
        if self._latest is None:
            message = "Frame delivery needs the initial reset image."
            raise RuntimeError(message)
        self._step += 1
        if self._step % settings.period_steps == 0:
            drop = self._drop_rng.random() < settings.drop_probability
            jitter = self._jitter_rng.randint(0, settings.jitter_steps)
            if drop and self._drops < settings.max_consecutive_drops:
                self._drops += 1
            else:
                self._drops = 0
                self._pending.append(_Capture(
                    self._step, self._step + self._delay + jitter,
                    frame.copy(), timestamp,
                ))
        for capture in self._pending:
            if capture.delivery_step <= self._step:
                self._latest = capture
        self._pending = [
            capture for capture in self._pending
            if capture.source_step > self._latest.source_step
        ]
        return self._latest.frame.copy()
