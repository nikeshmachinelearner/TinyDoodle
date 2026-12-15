import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.tiny_doodle import TinyDoodle

from src.v05.kinematics import (
    forward_kinematics,
    EDGES,
)

from src.v05.dataset import ACTIONS


WIDTH = 256
HEIGHT = 256
FPS = 10


def draw_frame(params):

    image = np.full(
        (HEIGHT, WIDTH, 3),
        255,
        dtype=np.uint8
    )

    joints = forward_kinematics(params)

    points = []

    for x, y in joints:

        points.append((
            int(np.clip(x, 0, 1) * (WIDTH - 1)),
            int(np.clip(y, 0, 1) * (HEIGHT - 1)),
        ))

    for a, b in EDGES:

        cv2.line(
            image,
            points[a],
            points[b],
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )

    # Head
    cv2.circle(
        image,
        points[0],
        12,
        (0, 0, 0),
        2,
        cv2.LINE_AA
    )

    # Nose
    cv2.circle(
        image,
        points[1],
        3,
        (0, 0, 0),
        -1
    )

    return image


def main(action, output):

    torch.set_num_threads(4)

    model = TinyDoodle(
        num_joints=6
    )

    model.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_v05.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    action_id = ACTIONS.index(action)

    with torch.inference_mode():

        sequence = model.generate(
            torch.tensor([action_id])
        )[0].numpy()

    sequence = sequence.reshape(30, 12)

    # Constrain the root to the canvas and
    # keep generated angles within a useful range.
    sequence[:, :2] = np.clip(
        sequence[:, :2], 0.15, 0.85
    )

    sequence[:, 2:] = np.clip(
        sequence[:, 2:], -np.pi, np.pi
    )

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT)
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Unable to initialize video writer"
        )

    try:
        for params in sequence:

            frame = draw_frame(params)

            writer.write(frame)

    finally:
        writer.release()

    print("Generated:", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=ACTIONS,
        default="walk"
    )

    parser.add_argument(
        "--output",
        default="outputs/v05_demo.mp4"
    )

    args = parser.parse_args()

    main(args.action, args.output)