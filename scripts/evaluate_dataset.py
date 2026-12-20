from pathlib import Path
import argparse
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.gole_reader.dataset import GoleSequenceDataset, collate_sequences
from src.gole_reader.model import load_model, ctc_greedy_decode

ROOT = Path(__file__).resolve().parents[1]


def sequence_lengths(widths, max_time):
    """Convert original image widths to CNN output sequence lengths."""
    lengths = torch.div(widths, 4, rounding_mode="floor")
    return lengths.clamp(min=1, max=max_time).to(dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate whole-number exact match on the Kaggle test split."
    )
    parser.add_argument("--dataset", default="data/external_kaggle")
    parser.add_argument("--model", default="models/gole_crnn.pt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--condition",
        default="as_captured",
        help="Use as_captured for real photos, or all for every condition."
    )
    args = parser.parse_args()

    conditions = None if args.condition == "all" else [args.condition]

    dataset = GoleSequenceDataset(
        (ROOT / args.dataset).resolve(),
        "test",
        include_conditions=conditions
    )

    if len(dataset) == 0:
        raise RuntimeError("No test images found. Check the dataset path and condition.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_sequences
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(ROOT / args.model, device)

    rows = []

    with torch.no_grad():
        for images, flat_targets, widths, target_lengths, row_ids, conditions_batch in loader:
            images = images.to(device)
            log_probs = model(images)

            input_lengths = sequence_lengths(widths, log_probs.size(0))

            offset = 0

            for i, target_length in enumerate(target_lengths.tolist()):
                target = flat_targets[offset:offset + target_length].tolist()
                offset += target_length

                valid_time = int(input_lengths[i].item())

                # Decode only the valid sequence for this image.
                prediction = ctc_greedy_decode(
                    log_probs[:valid_time, i:i + 1, :]
                )[0]

                expected = "".join(f"{value:02d}" for value in target)
                predicted = "".join(f"{value:02d}" for value in prediction)

                exact_match = expected == predicted

                if exact_match:
                    error_cause = "none"
                elif len(expected) != len(predicted):
                    error_cause = "length_or_segmentation"
                else:
                    error_cause = "glyph_recognition"

                rows.append({
                    "row_id": row_ids[i],
                    "condition": conditions_batch[i],
                    "expected_gole_value": expected,
                    "predicted_gole_value": predicted,
                    "expected_pairs": " ".join(
                        f"{value:02d}" for value in target
                    ),
                    "predicted_pairs": " ".join(
                        f"{value:02d}" for value in prediction
                    ),
                    "exact_match": exact_match,
                    "error_cause": error_cause
                })

    output_dir = ROOT / "reports"
    output_dir.mkdir(exist_ok=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(
        output_dir / "kaggle_test_predictions.csv",
        index=False
    )

    summary = {
        "test_images": int(len(frame)),
        "exact_matches": int(frame["exact_match"].sum()),
        "whole_number_exact_match_rate": float(
            frame["exact_match"].mean()
        ),
        "whole_number_exact_match_percentage": round(
            float(frame["exact_match"].mean()) * 100, 2
        ),
        "condition_evaluated": args.condition,
        "by_condition": {
            str(condition): {
                "count": int(len(group)),
                "exact_matches": int(group["exact_match"].sum()),
                "accuracy_percentage": round(
                    float(group["exact_match"].mean()) * 100, 2
                )
            }
            for condition, group in frame.groupby("condition")
        },
        "error_counts": {
            str(key): int(value)
            for key, value in frame["error_cause"].value_counts().items()
        },
        "status": "MEASURED ON KAGGLE TEST SPLIT"
    }

    (output_dir / "kaggle_test_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("\nSaved:")
    print(output_dir / "kaggle_test_predictions.csv")
    print(output_dir / "kaggle_test_summary.json")


if __name__ == "__main__":
    main()