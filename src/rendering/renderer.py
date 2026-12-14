import cv2
import numpy as np
from pathlib import Path

# TinyDoodle V0.1
# Lightweight stick-figure renderer

WIDTH = 128
HEIGHT = 128
FPS = 10

# Connections between body joints
SKELETON = [
    (0, 1),   # Head to neck
    (1, 2),   # Neck to left shoulder
    (1, 3),   # Neck to right shoulder
    (2, 4),   # Left arm
    (3, 5),   # Right arm
    (1, 6),   # Torso
    (6, 7),   # Left leg
    (6, 8),   # Right leg
]


def render_frame(joints):

    image = np.ones(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8
    ) * 255

    points = []

    for x, y in joints:

        px = int(np.clip(x, 0, 1) * (WIDTH - 1))
        py = int(np.clip(y, 0, 1) * (HEIGHT - 1))

        points.append((px, py))

    # Draw skeleton
    for start, end in SKELETON:

        cv2.line(
            image,
            points[start],
            points[end],
            (0, 0, 0),
            2,
        )

    # Draw head
    cv2.circle(
        image,
        points[0],
        9,
        (0, 0, 0),
        2,
    )

    # Draw face direction
    cv2.circle(
        image,
        points[9],
        2,
        (0, 0, 0),
        -1,
    )

    return image


def render_video(sequence, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Could not initialize MP4 video writer"
        )

    try:
        for joints in sequence:
            frame = render_frame(joints)
            writer.write(frame)
    finally:
        writer.release()

    print(f"Video saved: {output_path}")


if __name__ == "__main__":

    dataset = np.load(
        "data/processed/train.npz"
    )

    sequence = dataset["X"][0]

    render_video(
        sequence,
        "outputs/tinydoodle_demo.mp4"
    )