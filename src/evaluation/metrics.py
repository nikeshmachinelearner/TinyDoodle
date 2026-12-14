import torch


# Joint connections from our V0.1 renderer.
SKELETON = [
    (0, 1),
    (1, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (1, 6),
    (6, 7),
    (6, 8),
]


def motion_smoothness(sequence):
    """
    Mean squared acceleration.
    Lower is smoother.

    Input: [batch, frames, joints, 2]
    """

    velocity = sequence[:, 1:] - sequence[:, :-1]

    acceleration = velocity[:, 1:] - velocity[:, :-1]

    return acceleration.square().mean(dim=(1, 2, 3))


def limb_length_variation(sequence):
    """
    Relative temporal variation of skeleton edge lengths.
    Lower means more consistent proportions.
    """

    variations = []

    for start, end in SKELETON:

        lengths = torch.linalg.vector_norm(
            sequence[:, :, start] - sequence[:, :, end],
            dim=-1,
        )

        mean_length = lengths.mean(dim=1).clamp_min(1e-6)

        variation = (
            lengths.std(dim=1, unbiased=False) / mean_length
        )

        variations.append(variation)

    return torch.stack(variations, dim=1).mean(dim=1)


def boundary_violation(sequence):
    """
    Mean distance outside normalized canvas coordinates.
    Lower is better.
    """

    violations = (
        torch.relu(-sequence)
        + torch.relu(sequence - 1)
    )

    return violations.mean(dim=(1, 2, 3))


def motion_diversity(sequence):
    """
    Average pairwise distance between motion sequences.

    Higher means more variation, but not necessarily
    better animation quality.
    """

    flattened = sequence.flatten(start_dim=1)

    if len(flattened) < 2:
        return torch.tensor(0.0, device=sequence.device)

    distances = torch.pdist(flattened, p=2)

    return distances.mean()


def action_diagnostics(sequence, actions):
    """
    Action-specific movement measurements.

    Returns:
        Per-sample diagnostic values.

    These are not classification accuracy scores.
    """

    hip = sequence[:, :, 6]
    head = sequence[:, :, 0]
    right_hand = sequence[:, :, 5]

    horizontal_displacement = (
        hip[:, -1, 0] - hip[:, 0, 0]
    )

    vertical_range = (
        hip[:, :, 1].max(dim=1).values
        - hip[:, :, 1].min(dim=1).values
    )

    head_range = (
        head[:, :, 0].max(dim=1).values
        - head[:, :, 0].min(dim=1).values
    )

    hand_path = (
        right_hand[:, 1:] - right_hand[:, :-1]
    ).norm(dim=-1).sum(dim=1)

    return {
        "horizontal_displacement": horizontal_displacement,
        "vertical_range": vertical_range,
        "head_range": head_range,
        "hand_path": hand_path,
    }


def evaluate_motion(sequence):

    return {
        "smoothness": motion_smoothness(sequence),
        "limb_variation": limb_length_variation(sequence),
        "boundary_violation": boundary_violation(sequence),
    }