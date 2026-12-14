import os
import time

import psutil
import torch

from src.models.tiny_doodle import TinyDoodle
from src.rl.policy import DoodlePolicy


torch.set_num_threads(4)


def main():

    process = psutil.Process(os.getpid())

    generator = TinyDoodle()
    policy = DoodlePolicy()

    generator.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_v02.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    policy.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_rl_v03.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    generator.eval()
    policy.eval()

    actions = torch.tensor([1])

    # Warm-up
    with torch.inference_mode():
        for _ in range(20):
            latent = policy.generate(actions)
            generator.decode(latent, actions)

    timings = []

    with torch.inference_mode():

        for _ in range(100):

            start = time.perf_counter()

            latent = policy.generate(actions)

            generator.decode(latent, actions)

            timings.append(
                (time.perf_counter() - start) * 1000
            )

    timings.sort()

    mean_latency = sum(timings) / len(timings)
    p95_latency = timings[94]

    ram_mb = process.memory_info().rss / (1024 ** 2)

    total_parameters = (
        sum(p.numel() for p in generator.parameters())
        + sum(p.numel() for p in policy.parameters())
    )

    print("\nTinyDoodle Edge Benchmark")
    print("=" * 40)

    print(f"Total parameters: {total_parameters:,}")
    print(f"Mean inference: {mean_latency:.3f} ms")
    print(f"P95 inference: {p95_latency:.3f} ms")
    print(f"Process RAM snapshot: {ram_mb:.2f} MB")

    print("\nNotes:")
    print("- Measures policy + decoder only.")
    print("- Does not include rendering or MP4 encoding.")
    print("- RAM is a snapshot, not measured peak usage.")


if __name__ == "__main__":
    main()