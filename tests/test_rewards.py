import torch

from src.rl.rewards import total_reward


def test_reward_shape():

    sequences = torch.rand(
        4, 30, 10, 2
    )

    actions = torch.tensor(
        [0, 1, 2, 3]
    )

    rewards = total_reward(
        sequences,
        actions
    )

    assert rewards.shape == (4,)
    assert torch.isfinite(rewards).all()

    print("Reward system test passed!")
    print("Rewards:", rewards)


if __name__ == "__main__":
    test_reward_shape()