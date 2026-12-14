import numpy as np
from pathlib import Path

# TinyDoodle V0.1
# Synthetic motion dataset generator

ACTIONS = [
    "stand",
    "walk",
    "run",
    "jump",
    "wave",
    "look_around",
]

NUM_FRAMES = 30
NUM_JOINTS = 10
SAMPLES_PER_ACTION = 200

OUTPUT_DIR = Path("data/processed")

rng = np.random.default_rng(42)


def generate_motion(action, frames=NUM_FRAMES):
    """
    Generate a sequence of 2D stick-figure joint coordinates.

    Shape:
        (frames, joints, xy)
    """

    sequence = []

    speed = rng.uniform(0.8, 1.2)
    amplitude = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0, 2 * np.pi)

    for frame in range(frames):

        t = frame / frames

        cycle = 2 * np.pi * t * speed

        # Default body position
        center_x = 0.5
        center_y = 0.5

        arm_swing = 0.0
        leg_swing = 0.0
        jump_height = 0.0
        head_turn = 0.0

        if action == "stand":
            center_y += 0.005 * np.sin(cycle + phase)

        elif action == "walk":
            center_x += 0.15 * t
            arm_swing = 0.05 * np.sin(4 * cycle + phase)
            leg_swing = 0.06 * np.sin(4 * cycle + phase)

        elif action == "run":
            center_x += 0.25 * t
            arm_swing = 0.09 * np.sin(8 * cycle + phase)
            leg_swing = 0.10 * np.sin(8 * cycle + phase)

        elif action == "jump":
            jump_height = 0.15 * abs(np.sin(np.pi * t))
            center_y -= jump_height

        elif action == "wave":
            arm_swing = 0.07 * np.sin(6 * cycle + phase)

        elif action == "look_around":
            head_turn = 0.035 * np.sin(2 * cycle + phase)

        arm_swing *= amplitude
        leg_swing *= amplitude

        joints = np.array(
            [
                [center_x + head_turn, center_y - 0.22],
                [center_x, center_y - 0.13],
                [center_x - 0.06, center_y - 0.11],
                [center_x + 0.06, center_y - 0.11],
                [center_x - 0.10 + arm_swing, center_y + 0.03],
                [
                    center_x + 0.10 - arm_swing,
                    center_y - 0.12 if action == "wave"
                    else center_y + 0.03
                ],
                [center_x, center_y + 0.08],
                [center_x - 0.07 + leg_swing, center_y + 0.25],
                [center_x + 0.07 - leg_swing, center_y + 0.25],
                [center_x + head_turn + 0.02, center_y - 0.22],
            ],
            dtype=np.float32,
        )

        sequence.append(joints)

    return np.stack(sequence)


def create_dataset():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequences = []
    labels = []

    print("Generating TinyDoodle dataset...")

    for action_id, action in enumerate(ACTIONS):

        for _ in range(SAMPLES_PER_ACTION):

            motion = generate_motion(action)

            sequences.append(motion)
            labels.append(action_id)

        print(f"Generated {SAMPLES_PER_ACTION} {action} sequences")

    X = np.stack(sequences).astype(np.float32)
    y = np.array(labels, dtype=np.int64)

    # Shuffle samples reproducibly
    indices = rng.permutation(len(X))

    X = X[indices]
    y = y[indices]

    split = int(0.8 * len(X))

    np.savez_compressed(
        OUTPUT_DIR / "train.npz",
        X=X[:split],
        y=y[:split],
    )

    np.savez_compressed(
        OUTPUT_DIR / "val.npz",
        X=X[split:],
        y=y[split:],
    )

    print("\nDataset generation complete!")
    print("Training samples:", split)
    print("Validation samples:", len(X) - split)
    print("Sequence shape:", X.shape[1:])


if __name__ == "__main__":
    create_dataset()