import torch
import torch.nn as nn
import numpy as np


# =======================
# 1. Dataset synthétique
# =======================
def generate_sine_dataset(n=2000, seq_len=24):
    t = np.arange(n)
    data = np.sin(0.1 * t)  # signal simple
    X, y = [], []

    for i in range(n - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])

    X = np.array(X).astype(np.float32).reshape(-1, seq_len, 1)
    y = np.array(y).astype(np.float32).reshape(-1, 1)

    return X, y


# =======================
# 2. Modèle simple LSTM
# =======================
class LSTMRegressor(nn.Module):
    def __init__(self, n_features=1, hidden_size=32, n_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)         # out: (batch, seq, hidden)
        last = out[:, -1, :]          # dernier timestep
        return self.fc(last)


# =======================
# 3. Initialisation propre
# =======================
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    if isinstance(m, nn.LSTM):
        for name, param in m.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)


# =======================
# 4. Programme de test
# =======================
def main():
    seq_len = 24
    X, y = generate_sine_dataset(n=2000, seq_len=seq_len)

    # Tensor
    X = torch.tensor(X)
    y = torch.tensor(y)

    # Mini-batch simple
    X_batch = X[:32]
    y_batch = y[:32]

    # Modèle
    model = LSTMRegressor()
    model.apply(init_weights)

    criterion = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("\n=== Forward pass de test ===")
    out = model(X_batch)
    print("Output mean/std :", out.mean().item(), out.std().item())

    print("\n=== Initial gradient check ===")
    loss = criterion(out, y_batch)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            print(f"{name:25s} grad_norm={p.grad.norm().item():.6f}")
    model.zero_grad()

    print("\n=== Entraînement sur 50 itérations ===")
    for step in range(50):
        opt.zero_grad()
        out = model(X_batch)
        loss = criterion(out, y_batch)
        loss.backward()
        opt.step()

        if step % 10 == 0:
            print(f"Step {step:3d} - Loss: {loss.item():.6f}")

    print("\n=== Valeurs finales (output vs target) ===")
    print("Prediction:", out[:5].detach().numpy().flatten())
    print("Target    :", y_batch[:5].numpy().flatten())


if __name__ == "__main__":
    main()
