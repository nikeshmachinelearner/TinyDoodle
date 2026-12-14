import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from src.models.tiny_doodle import TinyDoodle


# Configuration
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
BETA = 0.001

DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)

# Avoid excessive CPU thread usage
torch.set_num_threads(4)


def load_dataset(path):

    data = np.load(path)

    X = torch.tensor(
        data["X"], dtype=torch.float32
    )

    y = torch.tensor(
        data["y"], dtype=torch.long
    )

    return TensorDataset(X, y)


def loss_function(reconstructed, target, mu, logvar):

    reconstruction_loss = F.mse_loss(
        reconstructed, target
    )

    kl_loss = -0.5 * torch.mean(
        torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp(),
            dim=1,
        )
    )

    total_loss = reconstruction_loss + BETA * kl_loss

    return total_loss


def train():

    print("Starting TinyDoodle training...")

    train_dataset = load_dataset(
        "data/processed/train.npz"
    )

    val_dataset = load_dataset(
        "data/processed/val.npz"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
    )

    model = TinyDoodle().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    best_val_loss = float("inf")

    Path("checkpoints").mkdir(
        parents=True,
        exist_ok=True,
    )

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0

        for X, y in train_loader:

            X = X.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            reconstructed, mu, logvar = model(X, y)

            loss = loss_function(
                reconstructed, X, mu, logvar
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * len(X)

        train_loss /= len(train_dataset)

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for X, y in val_loader:

                X = X.to(DEVICE)
                y = y.to(DEVICE)

                reconstructed, mu, logvar = model(X, y)

                loss = loss_function(
                    reconstructed, X, mu, logvar
                )

                val_loss += loss.item() * len(X)

        val_loss /= len(val_dataset)

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                "checkpoints/tinydoodle_v02.pt",
            )

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

    elapsed = time.time() - start_time

    print("\nTraining complete!")
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("Model saved to checkpoints/tinydoodle_v02.pt")


if __name__ == "__main__":
    train()