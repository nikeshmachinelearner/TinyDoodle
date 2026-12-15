import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from src.models.tiny_doodle import TinyDoodle


torch.manual_seed(42)
torch.set_num_threads(4)

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
BETA = 0.001


def load_data(path):

    data = np.load(path)

    X = torch.tensor(
        data["X"],
        dtype=torch.float32
    ).reshape(-1, 30, 6, 2)

    y = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    return TensorDataset(X, y)



def loss_fn(pred, target, mu, logvar):

    # Root coordinates use ordinary squared error.
    root_loss = F.mse_loss(
        pred[:, :, :, :].reshape(-1, 30, 12)[:, :, :2],
        target.reshape(-1, 30, 12)[:, :, :2]
    )

    # Angles are periodic: pi and -pi represent
    # equivalent directions.
    pred_flat = pred.reshape(-1, 30, 12)
    target_flat = target.reshape(-1, 30, 12)

    angle_delta = (
        pred_flat[:, :, 2:]
        - target_flat[:, :, 2:]
    )

    angle_loss = (
        1.0 - torch.cos(angle_delta)
    ).mean()

    reconstruction = root_loss + angle_loss

    # Preserve frame-to-frame motion.
    pred_velocity = (
        pred_flat[:, 1:] - pred_flat[:, :-1]
    )

    target_velocity = (
        target_flat[:, 1:] - target_flat[:, :-1]
    )

    velocity_loss = F.mse_loss(
        pred_velocity,
        target_velocity
    )

    # Preserve changes in velocity.
    pred_acceleration = (
        pred_velocity[:, 1:]
        - pred_velocity[:, :-1]
    )

    target_acceleration = (
        target_velocity[:, 1:]
        - target_velocity[:, :-1]
    )

    acceleration_loss = F.mse_loss(
        pred_acceleration,
        target_acceleration
    )

    # CVAE regularization.
    kl = -0.5 * torch.mean(
        torch.sum(
            1 + logvar
            - mu.pow(2)
            - logvar.exp(),
            dim=1
        )
    )

    total_loss = (
        reconstruction
        + 0.001 * kl
        + 0.2 * velocity_loss
        + 0.1 * acceleration_loss
    )

    return total_loss


def main():

    train_data = load_data(
        "data/processed/v05/train.npz"
    )

    val_data = load_data(
        "data/processed/v05/val.npz"
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE
    )

    model = TinyDoodle(
        num_joints=6
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_loss = float("inf")

    Path("checkpoints").mkdir(
        exist_ok=True
    )

    start = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total = 0.0

        for X, y in train_loader:

            optimizer.zero_grad()

            pred, mu, logvar = model(X, y)

            loss = loss_fn(
                pred, X, mu, logvar
            )

            loss.backward()

            optimizer.step()

            total += loss.item() * len(X)

        train_loss = total / len(train_data)

        model.eval()

        val_total = 0.0

        with torch.inference_mode():

            for X, y in val_loader:

                pred, mu, logvar = model(X, y)

                loss = loss_fn(
                    pred, X, mu, logvar
                )

                val_total += loss.item() * len(X)

        val_loss = val_total / len(val_data)

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                model.state_dict(),
                "checkpoints/tinydoodle_v05.pt"
            )

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch+1}/{EPOCHS} "
                f"Train: {train_loss:.6f} "
                f"Val: {val_loss:.6f}"
            )

    print("\nTraining complete!")
    print("Best validation loss:", best_loss)
    print("Training seconds:", time.time() - start)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )


if __name__ == "__main__":
    main()