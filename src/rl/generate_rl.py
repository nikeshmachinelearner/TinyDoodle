import argparse
import time

import torch

from src.models.tiny_doodle import TinyDoodle
from src.rl.policy import DoodlePolicy
from src.rendering.renderer import render_video


ACTIONS = [
    "stand",
    "walk",
    "run",
    "jump",
    "wave",
    "look_around",
]


def generate_rl_video(action, output):

    torch.set_num_threads(4)

    if action not in ACTIONS:
        raise ValueError(
            f"Unsupported action: {action}"
        )

    generator = TinyDoodle()

    generator.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_v02.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    generator.eval()

    policy = DoodlePolicy()

    policy.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_rl_v03.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    policy.eval()

    action_id = ACTIONS.index(action)

    actions = torch.tensor(
        [action_id],
        dtype=torch.long,
    )

    start = time.perf_counter()

    with torch.inference_mode():

        latent = policy.generate(actions)

        sequence = generator.decode(
            latent,
            actions,
        )[0].numpy()

    inference_time = time.perf_counter() - start

    render_video(sequence, output)

    print(f"Action: {action}")

    print(
        f"RL inference time: {inference_time:.4f} seconds"
    )

    print(f"Video: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=ACTIONS,
        default="walk",
    )

    parser.add_argument(
        "--output",
        default="outputs/rl_doodle.mp4",
    )

    args = parser.parse_args()

    generate_rl_video(
        args.action,
        args.output,
    )