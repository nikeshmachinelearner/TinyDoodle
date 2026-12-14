import torch

from src.models.tiny_doodle import TinyDoodle
from src.rl.policy import DoodlePolicy
from src.rl.rewards import total_reward


torch.set_num_threads(4)


def evaluate():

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

    num_samples = 600

    # Balanced evaluation: 100 samples per action.
    actions = torch.arange(6).repeat_interleave(100)

    # Fixed seed makes repeated evaluations reproducible.
    torch.manual_seed(2026)

    with torch.inference_mode():

        # Original CVAE prior
        original_latent = torch.randn(
            num_samples,
            16,
        )

        original_sequences = generator.decode(
            original_latent,
            actions,
        )

        original_rewards = total_reward(
            original_sequences,
            actions,
        )

        # RL policy
        rl_latent = policy.generate(actions)

        rl_sequences = generator.decode(
            rl_latent,
            actions,
        )

        rl_rewards = total_reward(
            rl_sequences,
            actions,
        )

    original_mean = original_rewards.mean().item()
    rl_mean = rl_rewards.mean().item()

    print("\nTinyDoodle Evaluation")
    print("---------------------------")

    print(
        f"Original CVAE reward: {original_mean:.4f}"
    )

    print(
        f"RL policy reward:     {rl_mean:.4f}"
    )

    improvement = rl_mean - original_mean

    print(
        f"Reward difference:    {improvement:+.4f}"
    )

    print("\nPer-action rewards:")

    names = [
        "stand", "walk", "run",
        "jump", "wave", "look_around"
    ]

    for i, name in enumerate(names):

        mask = actions == i

        base = original_rewards[mask].mean().item()
        rl = rl_rewards[mask].mean().item()

        print(
            f"{name:12s} | "
            f"CVAE: {base:.4f} | "
            f"RL: {rl:.4f}"
        )


if __name__ == "__main__":
    evaluate()