import numpy as np

# TinyDoodle V0.5
# Fixed-length 2D articulated skeleton

BONES = {
    "torso": 0.18,
    "upper_arm": 0.10,
    "forearm": 0.09,
    "thigh": 0.13,
    "shin": 0.13,
}

PARAM_NAMES = [
    "root_x",
    "root_y",
    "torso_angle",
    "head_direction",
    "left_arm",
    "right_arm",
    "left_leg",
    "right_leg",
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
]

PARAM_DIM = len(PARAM_NAMES)


def point(origin, length, angle):
    return origin + length * np.array([
        np.sin(angle),
        np.cos(angle),
    ], dtype=np.float32)


def forward_kinematics(params):
    """
    Convert 12 motion parameters into
    a 14-joint articulated skeleton.

    Coordinate system:
        x increases right
        y increases downward
    """

    (
        root_x,
        root_y,
        torso_angle,
        head_direction,
        left_arm,
        right_arm,
        left_leg,
        right_leg,
        left_elbow,
        right_elbow,
        left_knee,
        right_knee,
    ) = params

    hip = np.array(
        [root_x, root_y],
        dtype=np.float32
    )

    neck = point(
        hip,
        BONES["torso"],
        np.pi + torso_angle
    )

    head = neck + np.array(
        [0.0, -0.055],
        dtype=np.float32
    )

    nose = head + np.array(
        [0.025 * np.cos(head_direction),
         0.006 * np.sin(head_direction)],
        dtype=np.float32
    )

    left_shoulder = neck + [-0.025, 0]
    right_shoulder = neck + [0.025, 0]

    left_elbow_pos = point(
        left_shoulder,
        BONES["upper_arm"],
        left_arm
    )

    right_elbow_pos = point(
        right_shoulder,
        BONES["upper_arm"],
        right_arm
    )

    left_hand = point(
        left_elbow_pos,
        BONES["forearm"],
        left_arm + left_elbow
    )

    right_hand = point(
        right_elbow_pos,
        BONES["forearm"],
        right_arm + right_elbow
    )

    left_hip = hip + [-0.018, 0]
    right_hip = hip + [0.018, 0]

    left_knee_pos = point(
        left_hip,
        BONES["thigh"],
        left_leg
    )

    right_knee_pos = point(
        right_hip,
        BONES["thigh"],
        right_leg
    )

    left_foot = point(
        left_knee_pos,
        BONES["shin"],
        left_leg + left_knee
    )

    right_foot = point(
        right_knee_pos,
        BONES["shin"],
        right_leg + right_knee
    )

    return np.array([
        head,
        nose,
        neck,
        left_shoulder,
        right_shoulder,
        left_elbow_pos,
        right_elbow_pos,
        left_hand,
        right_hand,
        hip,
        left_knee_pos,
        right_knee_pos,
        left_foot,
        right_foot,
    ], dtype=np.float32)


EDGES = [
    (2, 3),
    (2, 4),
    (3, 5),
    (5, 7),
    (4, 6),
    (6, 8),
    (2, 9),
    (9, 10),
    (10, 12),
    (9, 11),
    (11, 13),
]