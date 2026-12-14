import torch
import torch.nn as nn


class TinyDoodle(nn.Module):

    def __init__(
        self,
        num_actions=6,
        num_joints=10,
        hidden_size=64,
        latent_size=16,
        num_frames=30,
    ):
        super().__init__()

        self.num_frames = num_frames
        self.num_joints = num_joints
        self.latent_size = latent_size

        self.action_embedding = nn.Embedding(
            num_actions, 16
        )

        # Encoder: learn a representation of motion
        self.encoder = nn.GRU(
            input_size=num_joints * 2 + 16,
            hidden_size=hidden_size,
            batch_first=True,
        )

        self.fc_mu = nn.Linear(
            hidden_size, latent_size
        )

        self.fc_logvar = nn.Linear(
            hidden_size, latent_size
        )

        # Decoder: generate motion sequences
        self.decoder = nn.GRU(
            input_size=latent_size + 16 + 1,
            hidden_size=hidden_size,
            batch_first=True,
        )

        self.output_layer = nn.Linear(
            hidden_size,
            num_joints * 2,
        )

    def encode(self, x, actions):

        batch_size = x.shape[0]

        x = x.reshape(
            batch_size,
            self.num_frames,
            self.num_joints * 2,
        )

        action_emb = self.action_embedding(actions)

        action_emb = action_emb.unsqueeze(1).expand(
            -1, self.num_frames, -1
        )

        encoder_input = torch.cat(
            [x, action_emb], dim=-1
        )

        _, hidden = self.encoder(encoder_input)

        hidden = hidden[-1]

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    def decode(self, z, actions):

        batch_size = z.shape[0]

        action_emb = self.action_embedding(actions)

        time = torch.linspace(
            0, 1, self.num_frames,
            device=z.device,
        )

        time = time.reshape(
            1, self.num_frames, 1
        ).expand(batch_size, -1, -1)

        z = z.unsqueeze(1).expand(
            -1, self.num_frames, -1
        )

        action_emb = action_emb.unsqueeze(1).expand(
            -1, self.num_frames, -1
        )

        decoder_input = torch.cat(
            [z, action_emb, time],
            dim=-1,
        )

        output, _ = self.decoder(decoder_input)

        output = self.output_layer(output)

        return output.reshape(
            batch_size,
            self.num_frames,
            self.num_joints,
            2,
        )

    def forward(self, x, actions):

        mu, logvar = self.encode(x, actions)

        z = self.reparameterize(mu, logvar)

        reconstructed = self.decode(z, actions)

        return reconstructed, mu, logvar

    @torch.no_grad()
    def generate(self, actions):

        z = torch.randn(
            len(actions),
            self.latent_size,
            device=actions.device,
        )

        return self.decode(z, actions)
