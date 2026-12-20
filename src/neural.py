"""Cancellation challenger. The last layer emits log-odds for the weighted loss."""
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CancellationMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        return self.layers(inputs).squeeze(-1)


def parameter_count(width):
    linear = (width + 1) * 64 + (64 + 1) * 32 + (32 + 1)
    batch_norm = 2 * (64 + 32)
    return linear + batch_norm


@torch.no_grad()
def evaluate(model, inputs):
    model.eval()
    return model(inputs)


def train(x, y, x_val, y_val, checkpoint):
    """Train on CPU and return a new model restored from the best checkpoint."""
    width = x.shape[1]
    model = CancellationMLP(width)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == parameter_count(width)
    print(f"Parameters by formula: {parameter_count(width)}, PyTorch: {actual}")
    batches = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
    pos_weight = (y == 0).sum() / (y == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0
    )

    best_ap, best_epoch = -1.0, 0
    history = []
    for epoch in range(1, 61):
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        total = 0.0
        for inputs, targets in batches:
            optimizer.zero_grad()
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)

        val_logits = evaluate(model, x_val)
        ap = average_precision_score(y_val.numpy(), val_logits.sigmoid().numpy())
        history.append((epoch, total / len(y), ap, lr))
        scheduler.step(ap)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_logits = val_logits.clone()
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= 8:
            break

    restored = CancellationMLP(width)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    delta = (evaluate(restored, x_val) - best_logits).abs().max().item()
    assert delta <= 1e-6
    print(f"Best epoch {best_epoch} of {epoch}, reload max logit difference {delta:.3g}")
    return restored, history, best_epoch, delta
