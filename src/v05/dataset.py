import numpy as np
from pathlib import Path

ACTIONS = [
    "stand",
    "walk",
    "run",
    "jump",
    "wave",
    "look_around",
]

FRAMES = 30
SAMPLES_PER_ACTION = 200

rng = np.random.default_rng(42)


def make_sequence(action):

    sequence = []

    speed = rng.uniform(0.85, 1.15)
    amplitude = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0, 2 * np.pi)

    for frame in range(FRAMES):

        t = frame / (FRAMES - 1)

        cycle = (
            2 * np.pi * t * speed + phase
        )

        root_x = 0.5
        root_y = 0.55

        torso = 0.0
        head = 0.0

        left_arm = 0.35
        right_arm = -0.35

        left_leg = -0.12
        right_leg = 0.12

        left_elbow = 0.0
        right_elbow = 0.0

        left_knee = 0.0
        right_knee = 0.0

        if action == "stand":

            root_y += 0.005 * np.sin(cycle)

        elif action == "walk":

            root_x += 0.15 * t

            swing = amplitude * np.sin(
                3 * cycle
            )

            left_arm += 0.45 * swing
            right_arm += 0.45 * swing

            left_leg += 0.40 * swing
            right_leg -= 0.40 * swing

            left_knee = 0.20 * max(0, -swing)
            right_knee = -0.20 * max(0, swing)

        elif action == "run":

            root_x += 0.25 * t

            swing = amplitude * np.sin(
                6 * cycle
            )

            left_arm += 0.65 * swing
            right_arm += 0.65 * swing

            left_leg += 0.60 * swing
            right_leg -= 0.60 * swing

            left_knee = 0.45 * max(0, -swing)
            right_knee = -0.45 * max(0, swing)

        elif action == "jump":

            root_y -= (
                0.15 * np.sin(np.pi * t)
            )

            left_leg = -0.25
            right_leg = 0.25

            left_knee = 0.35
            right_knee = -0.35

        elif action == "wave":

            right_arm = (
                np.pi + 0.3 * np.sin(6 * cycle)
            )

            right_elbow = (
                0.25 * np.sin(6 * cycle)
            )

        elif action == "look_around":

            head = (
                0.9 * np.sin(2 * cycle)
            )

            torso = (
                0.05 * np.sin(2 * cycle)
            )

        params = np.array([
            root_x,
            root_y,
            torso,
            head,
            left_arm,
            right_arm,
            left_leg,
            right_leg,
            left_elbow,
            right_elbow,
            left_knee,
            right_knee,
        ], dtype=np.float32)

        sequence.append(params)

    return np.stack(sequence)


def main():

    output = Path("data/processed/v05")
    output.mkdir(
        parents=True,
        exist_ok=True
    )

    X = []
    y = []

    for action_id, action in enumerate(ACTIONS):

        for _ in range(SAMPLES_PER_ACTION):

            X.append(
                make_sequence(action)
            )

            y.append(action_id)

    X = np.stack(X)
    y = np.array(y, dtype=np.int64)

    indices = rng.permutation(len(X))

    X = X[indices]
    y = y[indices]

    split = int(len(X) * 0.8)

    np.savez_compressed(
        output / "train.npz",
        X=X[:split],
        y=y[:split],
    )

    np.savez_compressed(
        output / "val.npz",
        X=X[split:],
        y=y[split:],
    )

    print("TinyDoodle V0.5 dataset created!")
    print("Training:", split)
    print("Validation:", len(X) - split)
    print("Shape:", X.shape)


if __name__ == "__main__":
    main()