import numpy as np

from src.v05.kinematics import (
    forward_kinematics,
    BONES,
)


def test_bone_lengths():

    params = np.array([
        0.5, 0.55,
        0.1, 0.2,
        0.4, -0.4,
        -0.2, 0.2,
        0.3, -0.3,
        0.4, -0.4,
    ], dtype=np.float32)

    joints = forward_kinematics(params)

    segments = [
        (2, 9, BONES["torso"]),
        (3, 5, BONES["upper_arm"]),
        (4, 6, BONES["upper_arm"]),
        (5, 7, BONES["forearm"]),
        (6, 8, BONES["forearm"]),
        (10, 12, BONES["shin"]),
        (11, 13, BONES["shin"]),
    ]

    for a, b, expected in segments:

        actual = np.linalg.norm(
            joints[a] - joints[b]
        )

        assert np.isclose(
            actual,
            expected,
            atol=1e-6
        )

    print("V0.5 kinematics test passed!")


if __name__ == "__main__":
    test_bone_lengths()