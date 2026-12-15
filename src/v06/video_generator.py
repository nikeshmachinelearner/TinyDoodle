import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.tiny_doodle import TinyDoodle
from src.v05.dataset import ACTIONS
from src.v05.kinematics import (
    forward_kinematics,
    EDGES,
)
from src.v06.scene_planner import plan_scene


WIDTH = 854
HEIGHT = 480
FPS = 10

MAX_CHARACTERS = 5


def load_model():
    model = TinyDoodle(num_joints=6)

    candidates = [
        Path("checkpoints/tinydoodle_v051.pt"),
        Path("checkpoints/tinydoodle_v05.pt"),
    ]

    checkpoint = next(
        (p for p in candidates if p.exists()),
        None,
    )

    if checkpoint is None:
        raise FileNotFoundError(
            "Train TinyDoodle V0.5 or V0.5.1 first."
        )

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )
    )

    model.eval()
    print("Loaded model:", checkpoint)

    return model


def create_background(name):
    image = np.full(
        (HEIGHT, WIDTH, 3),
        255,
        dtype=np.uint8,
    )

    ground_y = int(HEIGHT * 0.83)

    cv2.line(
        image,
        (0, ground_y),
        (WIDTH, ground_y),
        (60, 60, 60),
        2,
    )

    if name in ("park", "forest"):
        positions = [70, WIDTH - 90]

        if name == "forest":
            positions = [65, 180, WIDTH - 190, WIDTH - 65]

        for x in positions:
            cv2.line(
                image,
                (x, ground_y),
                (x, ground_y - 100),
                (70, 70, 70),
                5,
            )

            cv2.circle(
                image,
                (x, ground_y - 125),
                40,
                (90, 90, 90),
                2,
            )

    elif name == "city":
        for x in range(20, WIDTH, 160):
            cv2.rectangle(
                image,
                (x, ground_y - 160),
                (x + 100, ground_y),
                (120, 120, 120),
                2,
            )

    return image


def generate_motion(model, action):
    action_id = ACTIONS.index(action)

    with torch.inference_mode():
        motion = model.generate(
            torch.tensor([action_id])
        )[0].numpy()

    motion = motion.reshape(30, 12)

    # Bound root coordinates and angular values.
    motion[:, :2] = np.clip(
        motion[:, :2], 0.15, 0.85
    )

    motion[:, 2:] = np.clip(
        motion[:, 2:], -np.pi, np.pi
    )

    return motion


def draw_character(
    canvas,
    parameters,
    anchor_x,
    ground_y,
    scale=180,
):
    joints = forward_kinematics(parameters)

    # Place the generated character relative to its hip.
    hip = joints[9]

    points = []

    for x, y in joints:
        px = int(anchor_x + (x - hip[0]) * scale)
        py = int(ground_y + (y - hip[1]) * scale)

        points.append((px, py))

    for start, end in EDGES:
        cv2.line(
            canvas,
            points[start],
            points[end],
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )

    cv2.circle(
        canvas,
        points[0],
        11,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.circle(
        canvas,
        points[1],
        3,
        (0, 0, 0),
        -1,
    )


def generate_video(prompt, duration, output):
    torch.set_num_threads(4)

    scene = plan_scene(prompt, duration)

    characters = scene["characters"][:MAX_CHARACTERS]

    print("Scene:", scene["background"])
    print("Characters:", len(characters))

    model = load_model()

    motions = [
        generate_motion(model, c["action"])
        for c in characters
    ]

    background = create_background(scene["background"])

    total_frames = scene["duration"] * FPS

    output = Path(output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Could not create MP4 video writer."
        )

    start_time = time.perf_counter()

    try:
        for frame_id in range(total_frames):
            frame = background.copy()

            for i, motion in enumerate(motions):
                # Repeat the 30-frame learned motion.
                motion_frame = frame_id % len(motion)
                parameters = motion[motion_frame].copy()

                # Position characters across the scene.
                anchor_x = (
                    WIDTH * (i + 1) / (len(characters) + 1)
                )

                # Apply the learned root displacement
                # relative to its first frame.
                displacement = (
                    parameters[0] - motion[0, 0]
                ) * 180

                anchor_x += displacement

                ground_y = int(HEIGHT * 0.62)

                # Preserve generated vertical motion.
                ground_y += int(
                    (parameters[1] - motion[0, 1]) * 180
                )

                draw_character(
                    frame,
                    parameters,
                    anchor_x,
                    ground_y,
                )

            writer.write(frame)

    finally:
        writer.release()

    elapsed = time.perf_counter() - start_time

    print("Video generated:", output)
    print(f"Rendering time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        required=True,
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--output",
        default="outputs/v06_story.mp4",
    )

    args = parser.parse_args()

    generate_video(
        args.prompt,
        args.duration,
        args.output,
    )