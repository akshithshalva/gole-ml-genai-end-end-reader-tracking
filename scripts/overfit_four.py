from pathlib import Path
import random
import torch
from torch import nn
from src.gole_reader.dataset import (
    GoleSequenceDataset,
    collate_sequences,
)
from src.gole_reader.model import GoleCRNN, ctc_greedy_decode
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external_kaggle"
OUTPUT = ROOT / "models" / "gole_crnn_four_sample_diagnostic.pt"
SEED = 42
STEPS = 150
LEARNING_RATE = 0.001
random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 65)
print("GOLE CRNN - FOUR IMAGE MEMORIZATION TEST")
print("=" * 65)
print("Device:", device)
dataset = GoleSequenceDataset(
    DATA,
    "train",
    include_conditions=["as_captured"],
)
# Select four distinct row IDs.
selected = []
seen = set()
for index, item in enumerate(dataset.items):
    path, target, row = item
    row_id = str(row["row_id"])
    if row_id not in seen:
        selected.append(index)
        seen.add(row_id)
    if len(selected) == 4:
        break
if len(selected) != 4:
    raise RuntimeError("Could not find four distinct training examples.")
batch = [dataset[i] for i in selected]
images, targets, widths, target_lengths, row_ids, conditions = (
    collate_sequences(batch)
)
images = images.to(device)
input_lengths = torch.div(
    widths,
    4,
    rounding_mode="floor",
).clamp(min=1).long()
print("\nSelected examples:")
offset = 0
for i, row_id in enumerate(row_ids):
    length = int(target_lengths[i])
    target = targets[offset:offset + length].tolist()
    pairs = [f"{x:02d}" for x in target]
    print(
        f"{row_id} | condition={conditions[i]} | "
        f"target={pairs} | width={widths[i].item()}"
    )
    offset += length
print("\nImage batch:", tuple(images.shape))
print("Targets:", targets.tolist())
print("Input lengths:", input_lengths.tolist())
print("Target lengths:", target_lengths.tolist())
model = GoleCRNN().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0,
)
criterion = nn.CTCLoss(
    blank=100,
    zero_infinity=False,
)
model.train()
print("\nStarting memorization test...\n")
for step in range(1, STEPS + 1):
    optimizer.zero_grad(set_to_none=True)
    log_probs = model(images)
    loss = criterion(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
    )
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite CTC loss at step {step}: {loss.item()}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0,
    )
    optimizer.step()
    if step == 1 or step % 10 == 0 or step == STEPS:
        model.eval()
        with torch.no_grad():
            predictions = model(images)
            decoded = []
            for i in range(4):
                valid_time = int(input_lengths[i].item())
                result = ctc_greedy_decode(
                    predictions[:valid_time, i:i + 1, :]
                )[0]
                decoded.append(result)
        print(f"Step {step:03d}/{STEPS} | CTC loss: {loss.item():.5f}")
        for i, prediction in enumerate(decoded):
            print(
                f"  {row_ids[i]} | predicted={prediction}"
            )
        model.train()
# Save diagnostic model separately.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
torch.save(
    {
        "model_state": model.state_dict(),
        "blank_id": 100,
        "diagnostic": "four_sample_memorization",
        "row_ids": list(row_ids),
        "steps": STEPS,
    },
    OUTPUT,
)
print("\n" + "=" * 65)
print("MEMORIZATION TEST FINISHED")
print("Diagnostic checkpoint:", OUTPUT)
print("=" * 65)
