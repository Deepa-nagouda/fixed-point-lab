from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class TinyWaveNet(nn.Module):
    def __init__(self, in_len: int = 128, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_synthetic_waves(n_samples: int = 2000, length: int = 128, fs: float = 16000.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32) / fs
    X = np.zeros((n_samples, 1, length), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)
    freqs = [600.0, 1500.0, 2800.0, 4200.0]

    for i in range(n_samples):
        cls = i % len(freqs)
        f = freqs[cls] * rng.uniform(0.95, 1.05)
        phase = rng.uniform(0, 2 * np.pi)
        noise = rng.normal(0.0, 0.15, size=length).astype(np.float32)
        X[i, 0] = 0.8 * np.sin(2 * np.pi * f * t + phase) + noise
        y[i] = cls

    return torch.from_numpy(X), torch.from_numpy(y)


def main():
    device = torch.device("cpu")
    X_train, y_train = make_synthetic_waves(2000, seed=42)
    X_val, y_val = make_synthetic_waves(400, seed=99)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    model = TinyWaveNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 8):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_val).argmax(dim=1)
            acc = (preds == y_val).float().mean().item()
        print(f"epoch {epoch}/7 | val_acc={acc:.4f}")

    Path("data").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "X_val": X_val, "y_val": y_val}, "data/tiny_wavenet_fp32.pt")
    params = sum(p.numel() for p in model.parameters())
    print(f"Saved data/tiny_wavenet_fp32.pt | params={params}")


if __name__ == "__main__":
    main()