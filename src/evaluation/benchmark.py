import csv
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from src.models.tiny_doodle import TinyDoodle
from src.rl.policy import DoodlePolicy
from src.evaluation.metrics import (
    evaluate_motion,
    motion_diversity,
    action_diagnostics,
)


ACTIONS = [
    "stand",
    "walk",
    "run",
    "jump",
    "wave",
    "look_around",
]

SEEDS = [42, 123, 2026, 777, 999]
SAMPLES_PER_ACTION = 100

torch.set_num_threads(4)


def load_models():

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

    return generator, policy


def summarize(sequence, actions):

    metrics = evaluate_motion(sequence)
    diagnostics = action_diagnostics(sequence, actions)

    result = {
        key: value.mean().item()
        for key, value in metrics.items()
    }

    result["diversity"] = motion_diversity(sequence).item()

    for key, value in diagnostics.items():
        result[key] = value.mean().item()

    return result


def generate_samples(generator, policy, actions, seed):

    # Reproducible random sampling.
    torch.manual_seed(seed)

    with torch.inference_mode():

        baseline_latent = torch.randn(
            len(actions),
            generator.latent_size,
        )

        baseline = generator.decode(
            baseline_latent,
            actions,
        )

        # Independent sampling from trained RL policy.
        rl_latent = policy.generate(actions)

        rl = generator.decode(
            rl_latent,
            actions,
        )

    return baseline, rl


def benchmark():

    output_dir = Path("experiments/v04")
    output_dir.mkdir(parents=True, exist_ok=True)

    generator, policy = load_models()

    actions = torch.arange(
        len(ACTIONS)
    ).repeat_interleave(SAMPLES_PER_ACTION)

    rows = []

    print("\nTinyDoodle V0.4 Evaluation")
    print("=" * 45)

    for seed in SEEDS:

        baseline, rl = generate_samples(
            generator,
            policy,
            actions,
            seed,
        )

        for name, sequence in [
            ("CVAE", baseline),
            ("CVAE_RL", rl),
        ]:

            result = summarize(sequence, actions)

            row = {
                "seed": seed,
                "model": name,
                **result,
            }

            rows.append(row)

            print(
                f"Seed {seed} | {name:8s} | "
                f"Smoothness: {result['smoothness']:.6f} | "
                f"Limb variation: {result['limb_variation']:.6f} | "
                f"Diversity: {result['diversity']:.4f}"
            )

    csv_path = output_dir / "benchmark_results.csv"

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)

    # Paired differences across the same evaluation seeds.
    # This controls the seed list but not individual latent
    # samples, which are drawn independently.

    metrics = [
        "smoothness",
        "limb_variation",
        "boundary_violation",
        "diversity",
        "horizontal_displacement",
        "vertical_range",
        "head_range",
        "hand_path",
    ]

    summary = {}

    for metric in metrics:

        baseline_values = np.array([
            row[metric] for row in rows
            if row["model"] == "CVAE"
        ])

        rl_values = np.array([
            row[metric] for row in rows
            if row["model"] == "CVAE_RL"
        ])

        differences = rl_values - baseline_values

        summary[metric] = {
            "cvae_mean": float(baseline_values.mean()),
            "rl_mean": float(rl_values.mean()),
            "mean_difference": float(differences.mean()),
            "difference_std": float(
                differences.std(ddof=1)
            ),
        }

    summary_path = output_dir / "summary.json"

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nMean differences (RL - CVAE):")

    for metric, values in summary.items():

        print(
            f"{metric:25s}: "
            f"{values['mean_difference']:+.6f}"
        )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    benchmark()