from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PAIR_TO_ID = {f"{i:02d}": i for i in range(100)}
ID_TO_PAIR = {i: f"{i:02d}" for i in range(100)}

def _read_image(path: Path, height: int = 64, max_width: int = 640):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = image.shape
    new_w = max(32, int(round(w * height / h)))
    if new_w > max_width:
        scale = max_width / new_w
        height2 = max(32, int(round(height * scale)))
        new_w = max_width
        image = cv2.resize(image, (new_w, height2), interpolation=cv2.INTER_AREA)
        canvas = np.full((height, max_width), 255, np.uint8)
        y = (height - height2) // 2
        canvas[y:y+height2] = image
        image = canvas
    else:
        image = cv2.resize(image, (new_w, height), interpolation=cv2.INTER_AREA)
    # Dark ink becomes positive signal; keep background near zero.
    image = (255.0 - image.astype(np.float32)) / 255.0
    return image

def _parse_glyph_pairs(value):
    # Dataset's gole_glyphs column is documented as two-digit pairs.
    s = str(value).strip()
    pairs = [p for p in __import__("re").split(r"[\s,;|]+", s) if p]
    if not pairs:
        digits = "".join(ch for ch in s if ch.isdigit())
        if len(digits) % 2:
            raise ValueError(f"Odd number of digits in gole_glyphs={value!r}")
        pairs = [digits[i:i+2] for i in range(0, len(digits), 2)]
    if any(len(p) != 2 or not p.isdigit() for p in pairs):
        raise ValueError(f"Invalid Gole pair sequence: {value!r}")
    return [PAIR_TO_ID[p] for p in pairs]

class GoleSequenceDataset(Dataset):
    def __init__(self, dataset_root, split, include_conditions=None, height=64):
        self.root = Path(dataset_root)
        labels_path = self.root / "labels.csv"
        metadata_path = self.root / "metadata.csv"
        if not labels_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Expected labels.csv and metadata.csv in {self.root}. "
                "Point --dataset to the extracted Kaggle dataset root."
            )
        labels = pd.read_csv(labels_path, dtype={"row_id": str, "decimal": str, "gole_value": str, "gole_glyphs": str})
        metadata = pd.read_csv(metadata_path, dtype={"row_id": str, "file": str, "label": str})
        required_l = {"row_id", "gole_glyphs"}
        required_m = {"row_id", "file", "script", "split", "condition"}
        if not required_l.issubset(labels.columns) or not required_m.issubset(metadata.columns):
            raise ValueError(f"Unexpected CSV columns. labels={list(labels.columns)}, metadata={list(metadata.columns)}")
        meta = metadata[(metadata["script"].str.lower() == "gole") & (metadata["split"].str.lower() == split.lower())].copy()
        if include_conditions:
            meta = meta[meta["condition"].isin(include_conditions)]
        merged = meta.merge(labels[["row_id", "gole_glyphs", "gole_value"]], on="row_id", how="inner", validate="many_to_one")
        if merged.empty:
            raise RuntimeError(f"No Gole images found for split={split!r} under {self.root}")
        self.rows = merged.to_dict("records")
        self.height = height
        self.items = []
        missing = []
        for row in self.rows:
            rel = str(row["file"]).replace("\\", "/")
            path = self.root / rel
            if not path.exists():
                # Some Kaggle exports may include a leading dataset directory.
                path = self.root / Path(rel).name
            if not path.exists():
                missing.append(str(path))
                continue
            self.items.append((path, _parse_glyph_pairs(row["gole_glyphs"]), row))
        if not self.items:
            raise FileNotFoundError("No image files resolved from metadata.csv. First missing paths: " + ", ".join(missing[:3]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, target, row = self.items[index]
        image = _read_image(path, self.height)
        return torch.from_numpy(image).unsqueeze(0), torch.tensor(target, dtype=torch.long), str(row["row_id"]), str(row["condition"])

def collate_sequences(batch):
    images, targets, row_ids, conditions = zip(*batch)
    max_w = max(x.shape[-1] for x in images)
    # Width padded to a multiple of 4 for the CNN.
    max_w = ((max_w + 3) // 4) * 4
    padded = torch.zeros((len(images), 1, images[0].shape[-2], max_w), dtype=torch.float32)
    widths = []
    for i, image in enumerate(images):
        w = image.shape[-1]
        padded[i, :, :, :w] = image
        widths.append(w)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat_targets = torch.cat(targets)
    return padded, flat_targets, torch.tensor(widths, dtype=torch.long), target_lengths, row_ids, conditions
