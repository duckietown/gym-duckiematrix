# Copyright (c) 2026 Duckietown contributors

"""Optional image degradation at the Gym policy observation boundary."""

from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

if TYPE_CHECKING:
    from gym_duckiematrix.episode import CameraEffectsSettings


def _rgb_lookup(
    levels: list[int], values: NDArray[np.float64],
) -> NDArray[np.float32]:
    return np.stack([
        np.interp(np.arange(256), levels, channel) for channel in values.T
    ], axis=-1).astype(np.float32)


class CameraEffects:
    """Apply each episode's settings once per captured RGB image."""

    def __init__(self, settings: "CameraEffectsSettings") -> None:
        """Use a random stream belonging exclusively to this episode."""
        self._settings = settings
        self._rng = np.random.default_rng(settings.seed)
        self._gain = np.array(settings.white_balance_rgb, dtype=np.float32)
        calibration = settings.decoded_rgb_calibration
        self._calibration = None
        if calibration is not None:
            points = calibration.points
            levels = [point.input_level_8bit for point in points]
            mean = np.array([point.mean_rgb_8bit for point in points])
            pixel_std = np.array([
                point.pixel_std_rgb_8bit for point in points
            ])
            row_std = np.array([point.row_std_rgb_8bit for point in points])
            self._calibration = (
                _rgb_lookup(levels, mean),
                np.sqrt(_rgb_lookup(levels, np.square(pixel_std))),
                np.sqrt(_rgb_lookup(levels, np.square(row_std))),
            )
        self._tone = any((
            settings.white_balance_rgb != (1.0, 1.0, 1.0),
            settings.gamma != 1,
            settings.vignette,
            settings.noise_std_8bit,
        ))

    def apply(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Change policy pixels but retain the frame's identity."""
        settings = self._settings
        if self._tone:
            frame = self._apply_tone(frame)
        if self._calibration is not None:
            frame = self._apply_calibration(frame, self._calibration)
        if settings.blur_radius_px == 0 and settings.jpeg_quality is None:
            return frame
        image = Image.fromarray(frame)
        if settings.blur_radius_px:
            image = image.filter(
                ImageFilter.GaussianBlur(radius=settings.blur_radius_px),
            )
        if settings.jpeg_quality is None:
            return np.asarray(image, dtype=np.uint8)
        with BytesIO() as encoded:
            image.save(encoded, format="JPEG", quality=settings.jpeg_quality)
            encoded.seek(0)
            with Image.open(encoded) as degraded:
                return np.asarray(degraded, dtype=np.uint8)

    def _apply_calibration(
        self,
        frame: NDArray[np.uint8],
        tables: tuple[
            NDArray[np.float32], NDArray[np.float32], NDArray[np.float32],
        ],
    ) -> NDArray[np.uint8]:
        mean, pixel_std, row_std = tables
        channels = np.arange(3)
        pixels = mean[frame, channels]
        pixel_noise = self._rng.standard_normal(frame.shape, dtype=np.float32)
        rows = self._rng.standard_normal(
            (frame.shape[0], 1, 3), dtype=np.float32,
        )
        pixels += pixel_noise * pixel_std[frame, channels]
        pixels += rows * row_std[frame, channels]
        return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)

    def _apply_tone(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        settings = self._settings
        pixels = frame.astype(np.float32) * self._gain
        if settings.vignette:
            height, width = frame.shape[:2]
            ys = (2 * (np.arange(height, dtype=np.float32) + 0.5) / height) - 1
            xs = (2 * (np.arange(width, dtype=np.float32) + 0.5) / width) - 1
            falloff = (ys[:, None] ** 2 + xs ** 2) * (0.5 * settings.vignette)
            pixels *= (1 - falloff)[..., None]
        if settings.gamma != 1:
            pixels /= 255
            np.power(pixels, settings.gamma, out=pixels)
            pixels *= 255
        if settings.noise_std_8bit:
            noise = self._rng.standard_normal(pixels.shape, dtype=np.float32)
            pixels += noise * settings.noise_std_8bit
        return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)
