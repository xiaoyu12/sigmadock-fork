import math

import torch

from sigmadock.diff import se3_flow, so3_utils


def test_rotation_log_round_trip_near_identity_and_pi():
    axes = torch.nn.functional.normalize(
        torch.tensor([[1.0, -2.0, 3.0], [0.0, 1.0, 0.0], [-4.0, 1.0, 2.0]], dtype=torch.float64),
        dim=-1,
    )
    angles = torch.tensor([0.0, 1e-9, 0.1, math.pi - 0.01, math.pi - 1e-8, math.pi], dtype=torch.float64)
    rotations = so3_utils.Exp(angles[:, None, None] * axes)

    recovered = se3_flow.rotation_log(rotations)

    torch.testing.assert_close(recovered.norm(dim=-1), angles[:, None].expand(-1, len(axes)), atol=1e-10, rtol=0)
    torch.testing.assert_close(so3_utils.Exp(recovered), rotations, atol=1e-10, rtol=0)


def test_interpolation_velocities_advance_noncommuting_fragment_frames():
    source_translation = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=torch.float64)
    target_translation = torch.zeros_like(source_translation)
    source_rotation = so3_utils.Exp(torch.tensor([[0.2, 0.0, 0.0], [0.0, 0.0, -0.5]], dtype=torch.float64))
    target_rotation = so3_utils.Exp(torch.tensor([[0.0, 0.7, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64))
    time = torch.tensor([0.0, 0.6], dtype=torch.float64)

    translation, rotation, linear, angular = se3_flow.interpolate(
        source_translation, source_rotation, target_translation, target_rotation, time
    )
    final_translation, final_rotation = se3_flow.advance(translation, rotation, linear, angular, 1 - time[:, None])

    torch.testing.assert_close(translation[0], source_translation[0])
    torch.testing.assert_close(rotation[0], source_rotation[0])
    torch.testing.assert_close(final_translation, target_translation)
    torch.testing.assert_close(final_rotation, target_rotation)
