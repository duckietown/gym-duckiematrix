# Copyright (c) 2026 Duckietown contributors

"""Fit Gym policy RGB response from repeated, stationary captures."""

from typing import TYPE_CHECKING

import numpy as np

from gym_duckiematrix.episode import (
    DecodedRgbCalibration,
    DecodedRgbCalibrationPoint,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray


def _rgb(values: "NDArray[np.float64]") -> tuple[float, float, float]:
    return float(values[0]), float(values[1]), float(values[2])


def fit_decoded_rgb_calibration(
    flat_fields: "Mapping[int, NDArray[np.uint8]]",
    *,
    analog_gain: float,
    exposure_s: float,
) -> DecodedRgbCalibration:
    """Fit response and temporal noise at one fixed gain and exposure.

    Map each reference 8-bit gray level to an RGB stack of shape
    (captures, height, width, 3). Include dark (0) and bright (255)
    references and use distinct captures, not repeated delivered frames.
    """
    points = []
    image_shape = None
    for level, frames in sorted(flat_fields.items()):
        match frames.shape:
            case (count, height, width, 3) if (
                count > 1 and height > 0 and width > 1
            ):
                pass
            case _:
                message = (
                    f"Level {level} needs at least two RGB captures, "
                    "each with at least two columns."
                )
                raise ValueError(message)
        if frames.dtype != np.uint8:
            message = f"Level {level} captures must be decoded uint8 RGB."
            raise ValueError(message)
        if image_shape is not None and frames.shape[1:] != image_shape:
            message = "Calibration captures must share an image shape."
            raise ValueError(message)
        image_shape = frames.shape[1:]
        mean = frames.mean(axis=(0, 1, 2), dtype=np.float64)
        total_variance = frames.var(
            axis=0, ddof=1, dtype=np.float64,
        ).mean(axis=(0, 1))
        row_mean_variance = frames.mean(axis=2, dtype=np.float64).var(
            axis=0, ddof=1,
        ).mean(axis=0)
        # A row mean retains 1/width of the independent pixel variance.
        row_variance = np.clip(
            (width * row_mean_variance - total_variance) / (width - 1),
            0, total_variance,
        )
        points.append(DecodedRgbCalibrationPoint(
            input_level_8bit=level,
            mean_rgb_8bit=_rgb(mean),
            pixel_std_rgb_8bit=_rgb(np.sqrt(total_variance - row_variance)),
            row_std_rgb_8bit=_rgb(np.sqrt(row_variance)),
        ))
    return DecodedRgbCalibration(
        analog_gain=analog_gain, exposure_s=exposure_s, points=tuple(points),
    )
