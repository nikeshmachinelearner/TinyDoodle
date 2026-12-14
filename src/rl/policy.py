import torch
import torch.nn as nn
from torch.distributions import Normal


class DoodlePolicy(nn.Module):
    """
    Stochastic policy for TinyDoodle.

    Input:
        Action ID

    Output:
        Gaussian distribution over latent motion codes.
    """

    def __init__(
        self,
        num_actions=6,
        latent_size=16,
        hidden_size=32,
    ):
        super().__init__()

        self.latent_size = latent_size

        self.action_embedding = nn.Embedding(
            num_actions, 16
        )

        self.network = nn.Sequential(
            nn.Linear(16, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )

        self.mean_layer = nn.Linear(
            hidden_size, latent_size
        )

        self.log_std_layer = nn.Linear(
            hidden_size, latent_size
        )

        # Initialize close to the CVAE's N(0, I) prior.
        nn.init.zeros_(self.mean_layer.weight)
        nn.init.zeros_(self.mean_layer.bias)

        nn.init.zeros_(self.log_std_layer.weight)
        nn.init.zeros_(self.log_std_layer.bias)

    def forward(self, actions):

        embedding = self.action_embedding(actions)

        features = self.network(embedding)

        mean = self.mean_layer(features)

        log_std = self.log_std_layer(features)

        log_std = torch.clamp(
            log_std,
            min=-2.0,
            max=1.0,
        )

        std = torch.exp(log_std)

        return Normal(mean, std)

    def sample(self, actions):

        distribution = self.forward(actions)

        # Ordinary sampling is appropriate for REINFORCE.
        latent = distribution.sample()

        log_probability = (
            distribution.log_prob(latent).sum(dim=-1)
        )

        return latent, log_probability

    def generate(self, actions):

        with torch.no_grad():
            distribution = self.forward(actions)
            return distribution.sample()