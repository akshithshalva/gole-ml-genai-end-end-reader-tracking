from pathlib import Path
import sys
import csv
import torch
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gole_reader.dataset import (
    GoleSequenceDataset,
    collate_sequences,
)
from src.gole_reader.model import GoleCRNN, ctc_greedy_decode
DATA = ROOT / "data" / "external_kaggle"
CHECKPOINT = ROOT / "models" / "gole_four_sample_1000_diagnostic.pt"
REPORT = ROOT / "reports" / "four_sample_validation_predictions.csv"
device = torch.device("cpu")
if not CHECKPOINT.exists():
    raise FileNotFoundError(CHECKPOINT)
dataset = GoleSequenceDataset(
    DATA,
    split="validation",
    include_conditions=["as_captured"],
)
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_sequences,
)
checkpoint = torch.load(CHECKPOINT, map_location=device)
model = GoleCRNN().to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()
results = []
total = 0
exact_matches = 0
empty_predictions = 0
print("=" * 65)
print("FOUR-IMAGE CHECKPOINT - VALIDATION GENERALIZATION TEST")
print("=" * 65)
print("Checkpoint:", CHECKPOINT.name)
print("Validation images:", len(dataset))
with torch.no_grad():
    for images, targets, widths, target_lengths, row_ids, conditions in loader:
        images = images.to(device)
        log_probs = model(images)
        offset = 0
        for i, row_id in enumerate(row_ids):
            target_length = int(target_lengths[i])
            expected_ids = targets[offset:offset + target_length].tolist()
            offset += target_length
            valid_time = max(1, int(widths[i]) // 4)
            single_output = log_probs[:valid_time, i:i+1, :]
            predicted_ids = ctc_greedy_decode(single_output)[0]
            expected_pairs = [f"{x:02d}" for x in expected_ids]
            predicted_pairs = [f"{x:02d}" for x in predicted_ids]
            expected_value = "".join(expected_pairs)
            predicted_value = "".join(predicted_pairs)
            exact = predicted_ids == expected_ids
            total += 1
            exact_matches += int(exact)
            empty_predictions += int(len(predicted_ids) == 0)
            results.append({
                "row_id": row_id,
                "condition": conditions[i],
                "expected_pairs": " ".join(expected_pairs),
                "predicted_pairs": " ".join(predicted_pairs),
                "expected_gole_value": expected_value,
                "predicted_gole_value": predicted_value,
                "exact_match": exact,
            })
REPORT.parent.mkdir(parents=True, exist_ok=True)
with REPORT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
print("\nRESULTS")
print("-" * 65)
print("Total images:", total)
print("Exact matches:", exact_matches)
print("Incorrect:", total - exact_matches)
print("Empty predictions:", empty_predictions)
print("Exact-match accuracy:", f"{100 * exact_matches / max(total, 1):.2f}%")
print("\nFIRST 15 PREDICTIONS")
print("-" * 65)
for row in results[:15]:
    print(
        f"{row['row_id']} | "
        f"Expected: {row['expected_pairs']} | "
        f"Predicted: {row['predicted_pairs']} | "
        f"Exact: {row['exact_match']}"
    )
print("\nCSV report saved:", REPORT)
