import sys
import inspect
import torch
from pathlib import Path
from torch.utils.data import DataLoader
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.gole_reader.dataset import (
    GoleSequenceDataset,
    collate_sequences
)
from src.gole_reader.model import (
    GoleCRNN,
    load_model,
    ctc_greedy_decode
)
ROOT = PROJECT_ROOT / "data" / "external_kaggle"
CHECKPOINT = PROJECT_ROOT / "models" / "gole_crnn_original_only.pt"
DEVICE = "cpu"
BLANK_ID = 100
NUM_CLASSES = 101
print("\n========== PROJECT ==========")
print("Root:", PROJECT_ROOT)
print("Dataset exists:", ROOT.exists())
print("Checkpoint exists:", CHECKPOINT.exists())
print("\n========== MODEL OUTPUT FORMAT ==========")
print(inspect.getsource(GoleCRNN.forward))
print("\n========== CTC DECODER ==========")
print(inspect.getsource(ctc_greedy_decode))
model = load_model(str(CHECKPOINT), device=DEVICE)
model.eval()
print("\n========== MODEL DIAGNOSTICS ==========")
for split in ["train", "validation", "test"]:
    dataset = GoleSequenceDataset(
        dataset_root=ROOT,
        split=split,
        include_conditions=["as_captured"]
    )
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_sequences
    )
    total_images = 0
    total_timesteps = 0
    blank_timesteps = 0
    class_counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
    confidence_sum = 0.0
    decoded_nonempty = 0
    print(f"\n--- {split.upper()} ---")
    print("Images:", len(dataset))
    with torch.no_grad():
        for batch in loader:
            images, targets, widths, target_lengths, row_ids, conditions = batch
            output = model(images)
            # Model output is T x B x C.
            if output.ndim != 3 or output.shape[-1] != NUM_CLASSES:
                raise ValueError(
                    f"Unexpected output shape: {tuple(output.shape)}"
                )
            # Convert to B x T x C for per-image diagnostics.
            log_probs = output.permute(1, 0, 2).contiguous()
            predictions = log_probs.argmax(dim=-1)
            probabilities = log_probs.exp().max(dim=-1).values
            batch_size = predictions.shape[0]
            if batch_size != len(widths):
                raise ValueError(
                    f"Batch mismatch: predictions={batch_size}, "
                    f"widths={len(widths)}"
                )
            for i in range(batch_size):
                valid_steps = min(
                    int(widths[i].item()) // 4,
                    predictions.shape[1]
                )
                sequence = predictions[i, :valid_steps].tolist()
                decoded = []
                previous = None
                for token in sequence:
                    if token != BLANK_ID and token != previous:
                        decoded.append(token)
                    previous = token
                if decoded:
                    decoded_nonempty += 1
                valid_predictions = predictions[i, :valid_steps]
                class_counts += torch.bincount(
                    valid_predictions.cpu(),
                    minlength=NUM_CLASSES
                )
                blank_timesteps += (
                    valid_predictions == BLANK_ID
                ).sum().item()
                total_timesteps += valid_steps
                confidence_sum += probabilities[
                    i, :valid_steps
                ].sum().item()
                total_images += 1
                if total_images <= 5:
                    print(
                        "Sample:", row_ids[i],
                        "| valid steps:", valid_steps,
                        "| decoded count:", len(decoded),
                        "| decoded classes:", decoded[:20]
                    )
    print("\nImages:", total_images)
    print("Total timesteps:", total_timesteps)
    if total_timesteps > 0:
        print(
            "Blank timestep percentage:",
            round(100 * blank_timesteps / total_timesteps, 2),
            "%"
        )
        print(
            "Average maximum class probability:",
            round(confidence_sum / total_timesteps, 4)
        )
    print(
        "Non-empty decoded images:",
        decoded_nonempty,
        "/",
        total_images
    )
    print(
        "Most predicted classes:",
        [
            (int(i), int(class_counts[i]))
            for i in torch.argsort(
                class_counts,
                descending=True
            )[:15]
        ]
    )
print("\n========== DIAGNOSTIC COMPLETE ==========")

