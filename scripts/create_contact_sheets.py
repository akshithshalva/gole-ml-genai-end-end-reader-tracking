from pathlib import Path
import csv
import math
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external_kaggle"
META = DATA / "metadata.csv"
LABELS = DATA / "labels.csv"
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)
with META.open(encoding="utf-8-sig", newline="") as f:
    metadata = list(csv.DictReader(f))
with LABELS.open(encoding="utf-8-sig", newline="") as f:
    labels = {r["row_id"]: r for r in csv.DictReader(f)}
font = ImageFont.load_default()
CELL_W = 500
CELL_H = 145
IMAGE_W = 465
IMAGE_H = 95
COLUMNS = 3
for split in ["train", "validation"]:
    rows = [
        r for r in metadata
        if r["split"] == split
        and r["script"] == "gole"
        and r["condition"] == "as_captured"
    ]
    rows.sort(key=lambda r: r["row_id"])
    count = len(rows)
    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_W,
         math.ceil(count / COLUMNS) * CELL_H),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        row_id = row["row_id"]
        image_path = DATA / row["file"]
        if not image_path.exists():
            print("Missing image:", image_path)
            continue
        image = Image.open(image_path).convert("L")
        image.thumbnail((IMAGE_W, IMAGE_H))
        x = (index % COLUMNS) * CELL_W
        y = (index // COLUMNS) * CELL_H
        draw.text(
            (x + 8, y + 5),
            f"{row_id} | Page {row['page']}",
            fill="black",
            font=font,
        )
        label = labels.get(row_id, {})
        target = label.get("gole_glyphs", "LABEL MISSING")
        draw.text(
            (x + 8, y + 20),
            f"Expected: {target}",
            fill="black",
            font=font,
        )
        image_x = x + 8
        image_y = y + 40
        sheet.paste(image.convert("RGB"), (image_x, image_y))
        draw.rectangle(
            (x, y, x + CELL_W - 2, y + CELL_H - 2),
            outline="#cccccc",
        )
    output = OUT / f"gole_{split}_contact_sheet.png"
    sheet.save(output)
    print(f"{split}: {count} images")
    print("Saved:", output)
print("\nContact sheets generated successfully.")
