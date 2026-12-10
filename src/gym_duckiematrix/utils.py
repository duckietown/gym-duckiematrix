"""Utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from duckietown_messages.colors import RGBA
    from duckietown_messages.simulation import WorldEntityOutput


def require_next_gym_session(previous: int | None, received: int) -> None:
    """Reject a gap between consecutive Gym sessions."""
    if previous is not None and received != previous + 1:
        message = f"Expected Gym session {previous + 1}, got {received}."
        raise RuntimeError(message)


def _rgba_to_native(rgba: RGBA) -> dict[str, float]:
    return {"r": rgba.r, "g": rgba.g, "b": rgba.b, "a": rgba.a}


def world_entity_output_to_native(
    output: WorldEntityOutput,
) -> dict[str, Any]:
    """Encode the command fields consumed by the Engine's Gym bridge."""
    payload: dict[str, Any] = {}
    if (pwm := output.differential_pwm) is not None:
        payload["differential_pwm"] = {"left": pwm.left, "right": pwm.right}
    if (lights := output.car_lights) is not None:
        payload["car_lights"] = {
            "front_left": _rgba_to_native(lights.front_left),
            "front_right": _rgba_to_native(lights.front_right),
            "back_left": _rgba_to_native(lights.back_left),
            "back_right": _rgba_to_native(lights.back_right),
        }
    if (flag := output.state_reset_flag) is not None:
        payload["state_reset_flag"] = {"data": flag.data}
    if (pose := output.state_reset_pose) is not None:
        p, q = pose.position, pose.rotation
        reset_pose: dict[str, Any] = {
            "position": {"x": p.x, "y": p.y, "z": p.z},
            "rotation": {"w": q.w, "x": q.x, "y": q.y, "z": q.z},
        }
        if pose.source is not None:
            reset_pose["source"] = pose.source
        payload["state_reset_pose"] = reset_pose
    if (exposure := output.state_reset_camera_exposure) is not None:
        payload["state_reset_camera_exposure"] = exposure.model_dump()
    if (sun := output.state_reset_sun_direction) is not None:
        payload["state_reset_sun_direction"] = sun.model_dump()
    if (leds := output.state_reset_ego_leds) is not None:
        payload["state_reset_ego_leds"] = leds.model_dump()
    if (dynamics := output.state_reset_vehicle_dynamics) is not None:
        payload["state_reset_vehicle_dynamics"] = dynamics.model_dump()
    return payload


def quaternion_to_euler_angles(
    quaternion: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Convert a quaternion to Euler angles.

    Args:
        quaternion (tuple[float, float, float, float]): The input
        quaternion.

    Returns:
        tuple[float, float, float]: The corresponding Euler angles
        (roll, pitch, yaw).

    """
    w, x, y, z = quaternion
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x**2 + y**2)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    # Use 90 degrees if out of range
    pitch = np.pi / 2 * np.sign(sinp) if abs(sinp) >= 1 else np.arcsin(sinp)
    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw
