from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gole_reader.dataset import GoleSequenceDataset, collate_sequences
from src.gole_reader.model import GoleCRNN, ctc_greedy_decode
DATA = ROOT / "data" / "external_kaggle"
OUT = ROOT / "models" / "gole_single_sample_diagnostic.pt"
torch.manual_seed(42)
device = torch.device("cpu")
dataset = GoleSequenceDataset(
    DATA,
    split="train",
    include_conditions=["as_captured"]
)
sample = dataset[0]
images, targets, widths, target_lengths, row_ids, conditions = collate_sequences([sample])
model = GoleCRNN().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
criterion = torch.nn.CTCLoss(blank=100, zero_infinity=False)
images = images.to(device)
targets = targets.to(device)
input_lengths = torch.clamp(widths // 4, min=1, max=1000).to(device)
target_lengths = target_lengths.to(device)
print("Single-image memorization test")
print("Row:", row_ids[0])
print("Condition:", conditions[0])
print("Target:", targets.tolist())
print("Input length:", input_lengths.tolist())
print("Target length:", target_lengths.tolist())
for step in range(1, 501):
    model.train()
    optimizer.zero_grad()
    log_probs = model(images)
    loss = criterion(
        log_probs,
        targets,
        input_lengths,
        target_lengths
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    if step % 25 == 0 or step == 1:
        model.eval()
        with torch.no_grad():
            output = model(images)
            prediction = ctc_greedy_decode(output)[0]
        expected = targets.tolist()
        print(
            f"Step {step:03d} | "
            f"Loss {loss.item():.5f} | "
            f"Prediction {prediction} | "
            f"Expected {expected} | "
            f"Exact {prediction == expected}"
        )
torch.save(
    {
        "model_state": model.state_dict(),
        "row_id": row_ids[0],
        "target": targets.tolist(),
    },
    OUT
)
print("Saved:", OUT)
