import time
from pathlib import Path

import torch
from torch.distributions import kl_divergence

from src.models.tiny_doodle import TinyDoodle
from src.rl.policy import DoodlePolicy
from src.rl.rewards import total_reward


# Configuration

DEVICE = torch.device("cpu")

ITERATIONS = 10000
BATCH_SIZE = 32

LEARNING_RATE = 0.0003

KL_COEFFICIENT = 0.01

NUM_ACTIONS = 6

torch.manual_seed(42)
torch.set_num_threads(4)


def train_rl():

    print("Starting TinyDoodle RL training...")

    # Load pretrained generative model

    generator = TinyDoodle().to(DEVICE)

    generator.load_state_dict(
        torch.load(
            "checkpoints/tinydoodle_v02.pt",
            map_location=DEVICE,
            weights_only=True,
        )
    )

    generator.eval()

    # Freeze the generative model.
    # V0.3 trains only the policy.

    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    # Initialize RL policy

    policy = DoodlePolicy().to(DEVICE)

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=LEARNING_RATE,
    )

    Path("checkpoints").mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline = None

    best_reward = float("-inf")

    start_time = time.time()

    for iteration in range(1, ITERATIONS + 1):

        policy.train()

        # Sample actions uniformly

        actions = torch.randint(
            0,
            NUM_ACTIONS,
            (BATCH_SIZE,),
            device=DEVICE,
        )

        # Policy samples latent codes

        latent, log_probs = policy.sample(actions)

        # Frozen decoder generates motion

        with torch.no_grad():

            sequences = generator.decode(
                latent,
                actions,
            )

            rewards = total_reward(
                sequences,
                actions,
            )

        # Moving reward baseline

        mean_reward = rewards.mean().item()

        if baseline is None:
            baseline = mean_reward
        else:
            baseline = (
                0.95 * baseline
                + 0.05 * mean_reward
            )

        # Policy-gradient advantage

        advantages = rewards - baseline

        policy_loss = -(
            log_probs * advantages.detach()
        ).mean()

        # Keep policy close to original CVAE prior

        distribution = policy(actions)

        prior = torch.distributions.Normal(
            torch.zeros_like(distribution.loc),
            torch.ones_like(distribution.scale),
        )

        kl_loss = kl_divergence(
            distribution,
            prior,
        ).sum(dim=-1).mean()

        total_loss = (
            policy_loss
            + KL_COEFFICIENT * kl_loss
        )

        optimizer.zero_grad()

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        if iteration % 50 == 0:

            print(
                f"Iteration {iteration}/{ITERATIONS} | "
                f"Reward: {mean_reward:.4f} | "
                f"KL: {kl_loss.item():.4f}"
            )

        # Preliminary checkpoint selection.
        # Later we will use independent evaluation seeds.

        if iteration % 50 == 0 and mean_reward > best_reward:

            best_reward = mean_reward

            torch.save(
                policy.state_dict(),
                "checkpoints/tinydoodle_rl_v03.pt",
            )

    elapsed = time.time() - start_time

    # Always save the final policy as well.

    torch.save(
        policy.state_dict(),
        "checkpoints/tinydoodle_rl_v03_final.pt",
    )

    print("\nRL training completed!")

    print(
        f"Training time: {elapsed:.2f} seconds"
    )

    print(
        f"Best training batch reward: {best_reward:.4f}"
    )

    print(
        "Saved best sampled policy to "
        "checkpoints/tinydoodle_rl_v03.pt"
    )


if __name__ == "__main__":
    train_rl()