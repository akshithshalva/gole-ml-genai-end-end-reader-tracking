import sys
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.gole_reader.dataset import (
    GoleSequenceDataset,
    collate_sequences
)
from src.gole_reader.model import GoleCRNN
ROOT = PROJECT_ROOT / "data" / "external_kaggle"
torch.manual_seed(42)
dataset = GoleSequenceDataset(
    ROOT,
    "train",
    include_conditions=None
)
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_sequences
)
model = GoleCRNN()
model.train()
criterion = nn.CTCLoss(
    blank=100,
    zero_infinity=True,
    reduction="none"
)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0005,
    weight_decay=0.0001
)
print("\n========== DATASET CHECK ==========")
print("Dataset size:", len(dataset))
print("Number of batches:", len(loader))
batch = next(iter(loader))
images, targets, widths, target_lengths, row_ids, conditions = batch
print("\n========== FIRST BATCH ==========")
print("Image shape:", tuple(images.shape))
print("Target tensor shape:", tuple(targets.shape))
print("Widths:", widths.tolist())
print("Target lengths:", target_lengths.tolist())
print("Row IDs:", list(row_ids))
print("Conditions:", list(conditions))
print("Target minimum:", targets.min().item())
print("Target maximum:", targets.max().item())
print("Target IDs:", targets.tolist())
input_lengths = torch.div(
    widths,
    4,
    rounding_mode="floor"
).clamp(min=1)
print("\nInput lengths:", input_lengths.tolist())
minimum_required = target_lengths.clone()
# CTC requires an additional timestep for every adjacent
# repeated target class.
start = 0
for i, length in enumerate(target_lengths.tolist()):
    sequence = targets[start:start + length].tolist()
    repeats = sum(
        sequence[j] == sequence[j - 1]
        for j in range(1, len(sequence))
    )
    minimum_required[i] += repeats
    start += length
print("Minimum CTC timesteps required:", minimum_required.tolist())
print(
    "CTC length feasibility:",
    bool(torch.all(input_lengths >= minimum_required))
)
print("\n========== FORWARD PASS ==========")
optimizer.zero_grad(set_to_none=True)
log_probs = model(images)
print("Log probabilities shape:", tuple(log_probs.shape))
print("All finite:", bool(torch.isfinite(log_probs).all()))
predictions = log_probs.argmax(dim=2)
print(
    "Predicted class distribution:",
    torch.bincount(
        predictions.flatten(),
        minlength=101
    ).tolist()
)
losses = criterion(
    log_probs,
    targets,
    input_lengths,
    target_lengths
)
print("Per-sample CTC losses:", losses.tolist())
print("Mean CTC loss:", losses.mean().item())
print("\n========== GRADIENT CHECK ==========")
loss = losses.mean()
loss.backward()
total_grad = 0.0
parameter_count = 0
for name, parameter in model.named_parameters():
    if parameter.grad is not None:
        grad_norm = parameter.grad.detach().norm().item()
        total_grad += grad_norm
        parameter_count += 1
        if "head" in name or "rnn" in name:
            print(name, "gradient norm:", round(grad_norm, 8))
print("Parameters with gradients:", parameter_count)
print("Sum of gradient norms:", total_grad)
optimizer.step()
print("\n========== DIAGNOSTIC COMPLETE ==========")
