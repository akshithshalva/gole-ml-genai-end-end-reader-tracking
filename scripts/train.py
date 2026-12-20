
from pathlib import Path
import argparse
import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.gole_reader.dataset import (
    GoleSequenceDataset,
    collate_sequences,
)
from src.gole_reader.model import GoleCRNN, ctc_greedy_decode


ROOT = Path(__file__).resolve().parents[1]


def sequence_lengths(widths, max_time):
    """
    CNN performs two horizontal 2x pooling operations.
    Therefore, output sequence width is floor(input_width / 4).
    """
    lengths = torch.div(widths, 4, rounding_mode="floor")
    return lengths.clamp(min=1, max=max_time).to(dtype=torch.long)


def validate(model, loader, device, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for (
            images,
            targets,
            widths,
            target_lengths,
            row_ids,
            conditions,
        ) in loader:

            images = images.to(device)

            log_probs = model(images)

            input_lengths = sequence_lengths(
                widths,
                log_probs.size(0),
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
            )

            total_loss += loss.item()

            for i, target_length in enumerate(
                target_lengths.tolist()
            ):

                valid_time = int(input_lengths[i].item())

                prediction = ctc_greedy_decode(
                    log_probs[
                        :valid_time,
                        i:i + 1,
                        :
                    ]
                )[0]

                start = target_lengths[:i].sum().item()

                truth = targets[
                    start:start + target_length
                ].tolist()

                correct += int(prediction == truth)
                total += 1

    average_loss = total_loss / max(len(loader), 1)
    accuracy = correct / max(total, 1)

    return average_loss, accuracy, correct, total


def save_checkpoint(
    model,
    output_path,
    best_accuracy,
    best_val_loss,
    data_root,
):
    torch.save(
        {
            "model_state": model.state_dict(),
            "blank_id": 100,
            "pair_mapping": (
                "class 0..99 maps to decimal pairs 00..99"
            ),
            "validation_sequence_exact_match": best_accuracy,
            "validation_loss": best_val_loss,
            "dataset": str(data_root),
        },
        output_path,
    )


def main():

    parser = argparse.ArgumentParser(
        description="Train the Gole CRNN sequence recognition model."
    )

    parser.add_argument(
        "--dataset",
        default="data/external_kaggle",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0005,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--out",
        default="models/gole_crnn.pt",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--train-condition",
        choices=["all", "as_captured"],
        default="all",
    )

    args = parser.parse_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_root = (ROOT / args.dataset).resolve()

    if not data_root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_root}"
        )

    # Training dataset
    train_conditions = (
        None
        if args.train_condition == "all"
        else ["as_captured"]
    )

    train_ds = GoleSequenceDataset(
        data_root,
        "train",
        include_conditions=train_conditions,
    )

    # Validation uses original captured images only.
    val_ds = GoleSequenceDataset(
        data_root,
        "validation",
        include_conditions=["as_captured"],
    )

    if len(train_ds) == 0:
        raise RuntimeError("Training dataset is empty.")

    if len(val_ds) == 0:
        raise RuntimeError("Validation dataset is empty.")

    print("=" * 60)
    print("GOLE NUMBER READER - TRAINING")
    print("=" * 60)

    print("Training samples:", len(train_ds))
    print("Validation samples:", len(val_ds))

    print("Training conditions:", args.train_condition)
    print("Validation condition: as_captured")

    # Data loaders
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_sequences,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_sequences,
    )

    # Device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    # Model
    model = GoleCRNN().to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # CTC loss
    criterion = nn.CTCLoss(
        blank=100,
        zero_infinity=True,
    )

    # Output directory
    output_path = (ROOT / args.out).resolve()
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = output_path.with_suffix(".metrics.json")

    # Best checkpoint tracking
    best_accuracy = -1.0
    best_val_loss = float("inf")

    history = []

    print("=" * 60)

    for epoch in range(args.epochs):

        model.train()

        running_loss = []

        for (
            images,
            targets,
            widths,
            target_lengths,
            row_ids,
            conditions,
        ) in train_loader:

            images = images.to(device)

            optimizer.zero_grad(set_to_none=True)

            log_probs = model(images)

            input_lengths = sequence_lengths(
                widths,
                log_probs.size(0),
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            running_loss.append(
                float(loss.item())
            )

        # Validation
        val_loss, val_accuracy, correct, total = validate(
            model,
            val_loader,
            device,
            criterion,
        )

        train_loss = (
            float(np.mean(running_loss))
            if running_loss
            else 0.0
        )

        record = {
            "epoch": epoch + 1,
            "training_loss": train_loss,
            "validation_loss": val_loss,
            "validation_exact_match": val_accuracy,
            "validation_correct": correct,
            "validation_total": total,
        }

        history.append(record)

        print(
            f"\nEpoch {epoch + 1}/{args.epochs}"
        )

        print(
            f"Training Loss: {train_loss:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f}"
        )

        print(
            f"Validation Exact Match: "
            f"{val_accuracy:.4f} "
            f"({correct}/{total})"
        )

        # Save if accuracy improves, or if accuracy ties
        # and validation loss improves.
        improved = (
            val_accuracy > best_accuracy
            or (
                val_accuracy == best_accuracy
                and val_loss < best_val_loss
            )
        )

        if improved:

            best_accuracy = val_accuracy
            best_val_loss = val_loss

            save_checkpoint(
                model=model,
                output_path=output_path,
                best_accuracy=best_accuracy,
                best_val_loss=best_val_loss,
                data_root=data_root,
            )

            print(
                "Best checkpoint saved:",
                output_path,
            )

        # Save metrics after every epoch.
        metrics = {
            "device": str(device),
            "training_samples": len(train_ds),
            "validation_samples": len(val_ds),
            "training_condition": args.train_condition,
            "validation_condition": "as_captured",
            "best_validation_exact_match": best_accuracy,
            "best_validation_loss": best_val_loss,
            "history": history,
        }

        metrics_path.write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    print(
        "Best validation exact match:",
        best_accuracy,
    )

    print(
        "Best validation loss:",
        best_val_loss,
    )

    print("Model:", output_path)
    print("Metrics:", metrics_path)


if __name__ == "__main__":
    main()
