# Copyright (c) 2026 Duckietown contributors

"""Inputs and realized settings for a Gym episode reset."""

from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated, Self

from duckietown_messages.simulation import (
    CameraExposure,
    EgoLedProfile,
    SunDirection,
    VehicleDynamics,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_SAMPLED_DELAY_STEPS = 32
_MAX_DELIVERY_STEPS = 32
_MAX_RGB_LEVEL = 255
_ColorGain = Annotated[float, Field(strict=True, ge=0.5, le=2)]
_Level = Annotated[float, Field(ge=0, le=_MAX_RGB_LEVEL)]
_RgbLevels = tuple[_Level, _Level, _Level]


@dataclass(frozen=True, slots=True)
class EpisodeSeed:
    """Identify a replica episode independently of Engine transport."""

    run_seed: int
    replica_id: str
    episode_index: int


class FrameDeliverySettings(BaseModel):
    """Configure policy-image delivery in simulation steps."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    period_steps: int = Field(ge=1, le=_MAX_DELIVERY_STEPS)
    jitter_steps: int = Field(ge=0, le=_MAX_DELIVERY_STEPS)
    drop_probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    max_consecutive_drops: int = Field(ge=1, le=_MAX_DELIVERY_STEPS)
    seed: int = Field(default=0, ge=0, lt=2**64)


class DecodedRgbCalibrationPoint(BaseModel):
    """Response and temporal noise at one reference gray level."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False,
    )

    input_level_8bit: int = Field(ge=0, le=_MAX_RGB_LEVEL)
    mean_rgb_8bit: _RgbLevels = Field(strict=False)
    pixel_std_rgb_8bit: _RgbLevels = Field(strict=False)
    row_std_rgb_8bit: _RgbLevels = Field(strict=False)


class DecodedRgbCalibration(BaseModel):
    """A decoded-RGB approximation at one measured gain and exposure."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False,
    )

    analog_gain: float = Field(gt=0)
    exposure_s: float = Field(gt=0)
    points: tuple[DecodedRgbCalibrationPoint, ...] = Field(
        strict=False, min_length=2,
    )

    @model_validator(mode="after")
    def _check_level_coverage(self) -> Self:
        levels = [point.input_level_8bit for point in self.points]
        if (
            levels[0] != 0 or levels[-1] != _MAX_RGB_LEVEL
            or any(left >= right for left, right in pairwise(levels))
        ):
            message = (
                "Calibration levels must strictly increase from 0 to 255."
            )
            raise ValueError(message)
        return self


class CameraEffectsSettings(BaseModel):
    """Calibratable effects on policy RGB, not on live telemetry."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False,
    )

    white_balance_rgb: tuple[_ColorGain, _ColorGain, _ColorGain] = Field(
        default=(1.0, 1.0, 1.0), strict=False,
    )
    gamma: float = Field(default=1.0, ge=0.5, le=2)
    vignette: float = Field(default=0.0, ge=0, le=0.8)
    noise_std_8bit: float = Field(default=0.0, ge=0, le=32)
    decoded_rgb_calibration: DecodedRgbCalibration | None = None
    blur_radius_px: float = Field(default=0.0, ge=0, le=4)
    jpeg_quality: int | None = Field(default=None, ge=1, le=100)
    seed: int = Field(default=0, ge=0, lt=2**64)

    @model_validator(mode="after")
    def _check_noise_source(self) -> Self:
        if self.decoded_rgb_calibration is not None and self.noise_std_8bit:
            message = (
                "Choose decoded_rgb_calibration or noise_std_8bit, not both."
            )
            raise ValueError(message)
        return self


class EpisodeSettings(BaseModel):
    """Concrete settings, not distributions, for one reset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_exposure: CameraExposure | None = None
    observation_delay_steps: int | None = Field(
        default=None, strict=True, ge=0, le=MAX_SAMPLED_DELAY_STEPS,
    )
    sun_direction: SunDirection | None = None
    ego_leds: EgoLedProfile | None = None
    frame_delivery: FrameDeliverySettings | None = None
    camera_effects: CameraEffectsSettings | None = None
    vehicle_dynamics: VehicleDynamics | None = None
