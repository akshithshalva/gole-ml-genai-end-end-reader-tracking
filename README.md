# Gole ML GenAI End-to-End Reader — Parcel Tracking Number

**Status: implementation scaffold / pilot prototype. Not production-validated.**

A Python computer-vision pipeline for detecting a Gole tracking-number region on a fictional parcel label, segmenting its symbols, classifying each 00–99 glyph, and decoding the result into a decimal tracking ID. The pipeline is deliberately fail-closed: if detection, segmentation or validation fails, it reports a read failure instead of guessing a parcel ID.

> Gole attribution: **Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://esetu.in**

![Sample validation contact sheet](reports/gole_validation_contact_sheet.png)

## What is included

- Synthetic parcel-label generator: fictional address text, a separate synthetic barcode area, official-font Gole symbols, perspective warp, lighting variation, blur and noise.
- OpenCV baseline region detector and left-to-right connected-component segmenter.
- PyTorch CNN classifier with 100 output classes (00–99).
- Python adapter calling the official Node package; Python does not implement Gole mappings.
- String-safe pair-by-pair decoder, 1–21 digit validation and expected-length handling.
- Gradio upload demo, real-photo evaluation script, per-image predictions and error categories.
- Unit tests for leading zeros and odd/even digit counts.

## Architecture

1. **Image input:** phone photo of a label.
2. **Detection:** OpenCV adaptive threshold + contour candidate selection. The baseline rejects very wide candidates likely to be barcode/address lines. A trained YOLO detector is a future upgrade, not claimed as implemented.
3. **Segmentation:** connected components sorted left-to-right.
4. **Recognition:** CNN predicts one of 100 Gole glyph classes per crop.
5. **Decoding:** recognized pair labels are converted through the official `@gole-number-system/gole-core` API. Each pair is decoded separately so a JavaScript `Number` never holds the full 21-digit ID.
6. **Validation:** class format, pair count, maximum length and original length are checked. Any uncertainty is surfaced for human review.

## Setup

Requirements: Python 3.10–3.12 recommended, Node.js 20+, npm, and optionally CUDA.

```bash
# 1. Clone your GitHub repository
# git clone https://github.com/akshithshalva/gole-ml-genai-end-end-reader-tracking.git
cd gole-ml-genai-end-end-reader-tracking

# 2. Python environment (Windows PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Official conversion package (pinned version)
npm install
npm run test:gole
npm run gole:vectors

# 4. Official PUA font
# Download the unmodified GoleStandard TTF from:
# https://github.com/esetu-solutions/gole-number-system-fonts
# Copy fonts/PUA/GoleStandard.ttf to assets/GoleStandard.ttf.
# Do not modify or commit the font unless its licence permits redistribution.

# 5. Dataset
# Download the public Kaggle dataset only after checking its current dataset licence.
# Extract/organise glyphs as data/external_kaggle/glyphs/00 ... /99.
# Preserve the original Kaggle files and attribution in data/external_kaggle/README.md.

# 6. Generate synthetic training augmentation
python scripts/generate_synthetic.py --count 500

# 7. Train (Kaggle glyphs + generated font-rendered augmentation)
python scripts/train.py --epochs 20

# 8. Launch the demo
python app.py
```

If the Kaggle download does not contain class folders named `00` through `99`, inspect its directory structure and map the provided class labels to these folder names without changing any glyph artwork. Do not assume the dataset licence: check the Kaggle dataset's licence field and any included terms before copying it into this repository or using it for training. Record the licence and author in `data/external_kaggle/README.md`.

## Gole packages and versions

| Package | Version / status | Use |
|---|---|---|
| `@gole-number-system/gole-core` | `1.0.0` | Official `toGole`, `golePairs`, `goleCount`, `toGolePUA`, `fromGolePUA` API |
| `@esetu-solutions/gole-number-system-fonts` | Installed as the core package dependency; npm resolves the dependency version in `package-lock.json` | Official GoleStandard font assets |
| Python package | No official Python package used | `src/gole_reader/gole_adapter.py` is a thin subprocess adapter to Node; no mapping table is implemented in Python |

The Node package is the conversion source of truth. `npm run gole:vectors` creates shared vectors in `data/gole_test_vectors.json`; `npm run test:gole` checks package-backed pair round trips. Do not replace the adapter with a handwritten Gole mapping.

## Leading zeros and long IDs

Tracking IDs are strings, never Python or JavaScript numeric values. A 21-digit ID cannot safely be represented by a JavaScript `Number`. The adapter calls `golePairs()` and converts each single two-digit PUA symbol with `fromGolePUA()` separately, then appends a two-character string. This avoids full-ID floating-point precision loss.

Gole pads an odd-length whole-number string on the left to complete its first pair. For example, the three-digit string `123` is encoded using the pair text `0123`. The original decimal length is not recoverable from the glyphs alone in the odd-length case. Therefore, this project requires `expected_digits` from the label/manifest or a trusted external schema; it removes exactly one format-padding zero only when that known length is odd. It never strips arbitrary leading zeros. For fixed-width IDs, set the fixed width explicitly. `minPairs` can preserve a configured minimum pair count when formatting, but it does not by itself distinguish every possible source ID length.

## Generate and evaluate

### Synthetic data

```bash
python scripts/generate_synthetic.py --count 600
python scripts/train.py --epochs 20
```

Generated labels are synthetic only. Their metrics must never be described as real-photo accuracy.

### Real photographed labels

1. Print at least 30 fictional tracking labels (target 100+), using the generated template or your own layout.
2. Photograph each physical print with varied angle, distance, lighting, shadows and mild blur.
3. Keep the barcode area untouched. Verify it remains scannable with a barcode scanner; record that result separately.
4. Put photos in `data/real/` and create `data/real/labels.csv` with `image,tracking_number,expected_digits,source` columns.
5. Keep the final test set separate from training and tuning.
6. Run:

```bash
python scripts/evaluate_real.py --manifest data/real/labels.csv
```

Outputs: `reports/real_test_predictions.csv` and `reports/real_test_summary.json`.

**Primary metric:** whole-number exact match = exact full tracking-ID matches / all real photographed labels. Per-glyph accuracy is diagnostic only and is not the headline result.

## Error taxonomy

| Category | Meaning |
|---|---|
| `detection_miss` | No plausible Gole-number region found or image unreadable |
| `segmentation` | No glyphs found or detected glyph count is inconsistent |
| `wrong_class` | One or more glyph classes differ from the ground truth |
| `ordering` | Recognized glyphs match the expected glyph set in reverse order (diagnostic heuristic) |
| `validation_reject` | Pair count, class format or expected ID length fails validation |
| `none` | Whole-number exact match |

The report CSV retains each filename, expected value, prediction, error category and diagnostic details. Save a small set of anonymised example crops under `reports/examples/` when performing the real test. Do not include real personal data.

## Results (fill only after running)

| Metric | Result | Evidence label |
|---|---:|---|
| Kaggle glyph train/validation split | `NOT RUN` | Measured when training completes |
| Synthetic label count | `NOT RUN` | Measured after generator run |
| Real photographed labels | `0` currently included | Measured; no photos supplied yet |
| Real whole-number exact match | `NOT MEASURED` | Must be measured on >=30 real photos (target >=100) |
| Barcode scan pass rate | `NOT MEASURED` | Must be checked with an actual scanner |

Never replace `NOT MEASURED` with an estimated or projected result. Include test date, camera/device, print size, lighting groups, test split procedure and all error counts in the final PDF report.

## Known limitations

- The OpenCV detector is a baseline contour heuristic, not a trained YOLO detector. Crowded layouts, rotated labels and low contrast may cause detection misses.
- Connected-component segmentation assumes individual Gole glyphs remain separable. Touching symbols or compression artefacts may merge components.
- A classifier is only meaningful after training on the legally usable Kaggle glyph dataset and evaluating it on unseen real prints.
- No real printed-and-photographed labels are bundled. The assessment's real-world exact-match requirement remains outstanding until you print and photograph them.
- The system must be treated as human-reviewed pilot software. Do not automatically route parcels on a low-confidence or failed read.

## Licence and attribution

This repository's original code is released under the MIT License in `LICENSE`. This does **not** relicense the Gole font, glyph artwork, Gole Number System, or third-party Kaggle dataset. The Gole font and system are subject to the Gole Number System Community Licence v1.0; keep font files unmodified and include the attribution line above. The official `gole-core` package code is MIT; the Gole font/system remain under their separate Community Licence. Review the current licence before redistribution or commercial use.

Kaggle dataset licence: **not verified in this repository**. Confirm the licence shown on the Kaggle dataset page and any dataset card before downloading, training or redistributing. Do not commit Kaggle files unless redistribution is permitted.

## Sources

- eSetu, Gole Number System: https://www.esetu.in/gole-number-system
- eSetu, Gole Number System Community Licence v1.0: https://www.esetu.in/gole-number-system/licence
- eSetu, Gole technology integration: https://www.esetu.in/gole-number-system/technology-integration
- Official npm package README and API: https://www.npmjs.com/package/@gole-number-system/gole-core
- Official font repository: https://github.com/esetu-solutions/gole-number-system-fonts
- Kaggle Gole Numerals Dataset: https://www.kaggle.com/datasets/revelly/gole-numerals-dataset (licence must be checked before use)

## AI assistance disclosure

AI assistance was used to draft the initial project scaffold, code structure, tests and documentation. The author must run the code, inspect the dataset licence, train/evaluate the model, capture real test photos, verify barcode readability, review the generated report, and make all final claims based on their own measured evidence.


## Kaggle paired-crop dataset pipeline (updated)

The Kaggle Gole Numerals Dataset is a **whole-number crop dataset**, not a `00`–`99` folder of individual glyphs. The updated pipeline uses a CNN + bidirectional LSTM + CTC sequence recognizer. It predicts a sequence of Gole glyph-pair classes directly from each cropped Gole number image.

Expected extraction layout (the folder containing `labels.csv` and `metadata.csv` is the dataset root):

```text
data/external_kaggle/
  labels.csv
  metadata.csv
  images/
    train/gole/...
    validation/gole/...
    test/gole/...
```

Run from the project root in the activated virtual environment:

```powershell
python -m scripts.train --dataset data/external_kaggle --epochs 30 --batch-size 8
python -m scripts.evaluate_dataset --dataset data/external_kaggle --model models/gole_crnn.pt --condition as_captured
python -m scripts.evaluate_dataset --dataset data/external_kaggle --model models/gole_crnn.pt --condition all
python app.py
```

The Gradio demo currently accepts a **cropped Gole number image**. The Kaggle data has number crops, not full parcel-label bounding boxes, so this training update does not claim a complete full-label detector. Full parcel-label detection and testing on at least 30 independently printed-and-photographed fictional labels remain separate work.

The dataset licence is the Gole Number System Community Licence v1.0. Retain the dataset's `LICENSE.md` and attribution. Do not redistribute the Kaggle dataset or altered glyph artwork. Confirm commercial-use permission against the full licence before any commercial use. Required credit: "Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in". Cite the Kaggle dataset and the IJAM paper as specified in its README.
