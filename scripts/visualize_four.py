from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from src.gole_reader.dataset import GoleSequenceDataset
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external_kaggle"
dataset = GoleSequenceDataset(
    DATA,
    "train",
    include_conditions=["as_captured"],
)
selected = []
seen = set()
for path, target, row in dataset.items:
    row_id = str(row["row_id"])
    if row_id not in seen:
        selected.append((path, target, row))
        seen.add(row_id)
    if len(selected) == 4:
        break
if len(selected) != 4:
    raise RuntimeError("Could not find four distinct images.")
canvas_width = 1500
row_height = 300
sheet = Image.new(
    "RGB",
    (canvas_width, row_height * 4),
    "white",
)
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("arial.ttf", 24)
except OSError:
    font = ImageFont.load_default()
for i, (path, target, row) in enumerate(selected):
    image = Image.open(path).convert("L")
    image = image.resize(
        (1200, 250),
        Image.Resampling.LANCZOS,
    )
    y = i * row_height
    sheet.paste(image.convert("RGB"), (20, y + 40))
    pairs = " ".join(f"{x:02d}" for x in target)
    draw.text(
        (20, y + 5),
        f"{row['row_id']} | EXPECTED: {pairs}",
        fill="black",
        font=font,
    )
output = ROOT / "reports" / "gole_four_sample_visual_check.png"
output.parent.mkdir(parents=True, exist_ok=True)
sheet.save(output)
print("Visualization saved:", output)
print("Image size:", sheet.size)
print("Rows:", len(selected))
