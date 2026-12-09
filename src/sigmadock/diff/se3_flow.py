import math

import torch

from sigmadock.diff import so3_utils


def rotation_log(rotation: torch.Tensor) -> torch.Tensor:
    """Return the principal rotation vector, including for rotations near pi."""
    matrix = rotation.double() if rotation.device.type != "mps" else rotation.float()
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    cosine = ((diagonal.sum(dim=-1) - 1) / 2).clamp(-1, 1)
    skew = so3_utils.vee(matrix - matrix.transpose(-1, -2)) / 2
    angle = torch.atan2(skew.norm(dim=-1), cosine)
    regular = skew / torch.sinc(angle / math.pi).clamp_min(1e-6)[..., None]

    # The skew part vanishes at pi. Recover the axis from the symmetric part
    # and use the skew part to choose its sign whenever the sign is observable.
    eye = torch.eye(3, dtype=matrix.dtype, device=matrix.device)
    symmetric = (matrix + matrix.transpose(-1, -2)) / 2 - cosine[..., None, None] * eye
    row_index = diagonal.argmax(dim=-1)
    row = symmetric.gather(-2, row_index[..., None, None].expand(*row_index.shape, 1, 3)).squeeze(-2)
    axis = torch.nn.functional.normalize(row, dim=-1)
    axis = torch.where((axis * skew).sum(dim=-1, keepdim=True) < 0, -axis, axis)
    near_pi = angle[..., None] * axis
    return torch.where((cosine < -0.9999)[..., None], near_pi, regular).to(rotation.dtype)


def advance(
    translation: torch.Tensor,
    rotation: torch.Tensor,
    linear_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    dt: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the fragment centers and left-multiply rotations in world coordinates."""
    # Keep the rotation update in the geometry dtype under mixed precision.
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        rotation = so3_utils.Exp(dt * angular_velocity.to(rotation)) @ rotation
    return translation + dt * linear_velocity.to(translation), rotation


def interpolate(
    source_translation: torch.Tensor,
    source_rotation: torch.Tensor,
    target_translation: torch.Tensor,
    target_rotation: torch.Tensor,
    time: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return poses and constant world-frame velocities for independent fragment paths."""
    linear_velocity = target_translation - source_translation
    with torch.autocast(device_type=source_rotation.device.type, enabled=False):
        relative_rotation = target_rotation @ source_rotation.transpose(-1, -2)
        angular_velocity = rotation_log(relative_rotation)
    translation, rotation = advance(
        source_translation, source_rotation, linear_velocity, angular_velocity, time[..., None]
    )
    return translation, rotation, linear_velocity, angular_velocity
