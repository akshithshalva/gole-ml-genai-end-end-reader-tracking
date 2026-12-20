from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gole_reader.dataset import (
    GoleSequenceDataset,
    collate_sequences,
)
from src.gole_reader.model import GoleCRNN, ctc_greedy_decode
DATA = ROOT / "data" / "external_kaggle"
OUT = ROOT / "models" / "gole_four_sample_1000_diagnostic.pt"
torch.manual_seed(42)
device = torch.device("cpu")
dataset = GoleSequenceDataset(
    DATA,
    split="train",
    include_conditions=["as_captured"],
)
selected = []
seen = set()
for sample in dataset:
    row_id = sample[2]
    if row_id not in seen:
        selected.append(sample)
        seen.add(row_id)
    if len(selected) == 4:
        break
if len(selected) != 4:
    raise RuntimeError("Could not find four distinct training images.")
images, targets, widths, target_lengths, row_ids, conditions = (
    collate_sequences(selected)
)
images = images.to(device)
targets = targets.to(device)
input_lengths = (widths // 4).clamp(min=1).to(device)
target_lengths = target_lengths.to(device)
model = GoleCRNN().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0,
)
criterion = torch.nn.CTCLoss(
    blank=100,
    zero_infinity=False,
)
expected = []
offset = 0
for length in target_lengths.tolist():
    expected.append(targets[offset:offset + length].tolist())
    offset += length
print("=" * 65)
print("GOLE FOUR-IMAGE MEMORIZATION TEST - 1000 STEPS")
print("=" * 65)
for i, row_id in enumerate(row_ids):
    print(
        f"{row_id} | condition={conditions[i]} | "
        f"target={expected[i]}"
    )
print("Batch shape:", tuple(images.shape))
print("Input lengths:", input_lengths.tolist())
print("Target lengths:", target_lengths.tolist())
for step in range(1, 1001):
    model.train()
    optimizer.zero_grad()
    log_probs = model(images)
    loss = criterion(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
    )
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss at step {step}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    if step % 50 == 0 or step == 1:
        model.eval()
        with torch.no_grad():
            output = model(images)
            predictions = ctc_greedy_decode(output)
        matches = 0
        print(f"\nStep {step:04d} | Loss={loss.item():.6f}")
        for i, row_id in enumerate(row_ids):
            exact = predictions[i] == expected[i]
            matches += int(exact)
            print(
                f"  {row_id}: predicted={predictions[i]} "
                f"expected={expected[i]} exact={exact}"
            )
        print(f"  Exact matches: {matches}/4")
torch.save(
    {
        "model_state": model.state_dict(),
        "row_ids": row_ids,
        "expected": expected,
    },
    OUT,
)
print("\nSaved diagnostic checkpoint:", OUT)
