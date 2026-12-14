import argparse
import time

import torch

from src.models.tiny_doodle import TinyDoodle
from src.rendering.renderer import render_video


ACTIONS = [
    "stand",
    "walk",
    "run",
    "jump",
    "wave",
    "look_around",
]


def generate_video(action, output):

    if action not in ACTIONS:
        raise ValueError(f"Unknown action: {action}")

    torch.set_num_threads(4)

    model = TinyDoodle()

    model.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_v02.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    model.eval()

    action_id = ACTIONS.index(action)

    action_tensor = torch.tensor(
        [action_id],
        dtype=torch.long,
    )

    start = time.perf_counter()

    with torch.inference_mode():

        sequence = model.generate(
            action_tensor
        )[0].numpy()

    elapsed = time.perf_counter() - start

    render_video(sequence, output)

    print(f"Action: {action}")
    print(f"AI inference time: {elapsed:.4f} seconds")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=ACTIONS,
        default="walk",
    )

    parser.add_argument(
        "--output",
        default="outputs/ai_doodle.mp4",
    )

    args = parser.parse_args()

    generate_video(
        args.action,
        args.output,
    )