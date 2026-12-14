import torch


def smoothness_reward(sequence):
    """
    Penalize abrupt changes in movement.

    sequence shape:
        [batch, frames, joints, 2]
    """

    velocity = sequence[:, 1:] - sequence[:, :-1]

    acceleration = velocity[:, 1:] - velocity[:, :-1]

    penalty = acceleration.square().mean(dim=(1, 2, 3))

    return torch.exp(-100.0 * penalty)


def pose_validity_reward(sequence):
    """
    Reward normalized coordinates inside [0, 1].
    """

    violations = (
        torch.relu(-sequence)
        + torch.relu(sequence - 1)
    )

    penalty = violations.mean(dim=(1, 2, 3))

    return torch.exp(-10.0 * penalty)


def action_reward(sequence, actions):
    """
    Initial action-specific motion reward.

    Action IDs:
    0 stand
    1 walk
    2 run
    3 jump
    4 wave
    5 look_around
    """

    batch = sequence.shape[0]
    reward = torch.zeros(batch, device=sequence.device)

    hip_x = sequence[:, :, 6, 0]
    hip_y = sequence[:, :, 6, 1]

    left_hand = sequence[:, :, 4, :]
    right_hand = sequence[:, :, 5, :]

    head_x = sequence[:, :, 0, 0]

    displacement = hip_x[:, -1] - hip_x[:, 0]
    vertical_range = hip_y.max(dim=1).values - hip_y.min(dim=1).values
    head_range = head_x.max(dim=1).values - head_x.min(dim=1).values

    hand_motion = (
        right_hand[:, 1:] - right_hand[:, :-1]
    ).abs().mean(dim=(1, 2))

    # These are heuristic targets, not learned judgments.
    targets = [
        torch.exp(-20 * displacement.abs()),
        torch.exp(-20 * (displacement - 0.15).abs()),
        torch.exp(-20 * (displacement - 0.25).abs()),
        torch.exp(-20 * (vertical_range - 0.15).abs()),
        torch.clamp(hand_motion * 50, 0, 1),
        torch.exp(-20 * (head_range - 0.07).abs()),
    ]

    for action_id, score in enumerate(targets):
        reward = torch.where(
            actions == action_id,
            score,
            reward
        )

    return reward


def total_reward(sequence, actions):

    smooth = smoothness_reward(sequence)
    valid = pose_validity_reward(sequence)
    action = action_reward(sequence, actions)

    return (
        0.3 * smooth
        + 0.2 * valid
        + 0.5 * action
    )