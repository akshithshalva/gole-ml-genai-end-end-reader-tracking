# Gole Tracking Number Reader

A research prototype for recognizing Gole numeral sequences from cropped, grayscale images using a CNN–BiLSTM–CTC recognizer.

> **Status: experimental / not assessment-ready as a reliable reader.** The current model has not demonstrated generalization to unseen pages. Do not use its predictions for operational parcel processing.

## Project scope

- Image recognizer: CRNN (convolutional feature extractor + bidirectional LSTM + CTC decoding).
- Input: a cropped Gole-number region, not a complete parcel-label photograph.
- Output: a sequence of Gole glyph-pair classes, followed by the project's Gole/decimal decoding logic.
- Dataset: the supplied Gole Numerals Dataset (v1), organized by page-level train/validation/test splits.
- Training and evaluation scripts are under `scripts/`; model and dataset code are under `src/gole_reader/`.

**Not implemented/verified:** robust localization of a Gole number on an entire parcel label, barcode detection/reading, or end-to-end parcel-label recognition. A cropped-image demo must not be described as a full label detector.

## Dataset

Expected dataset root: `data/external_kaggle/`

The supplied dataset contains 140 numbered examples across 10 source pages. Page-level splits are:
- Train: pages 1, 2, 3, 4 (56 examples)
- Validation: pages 5, 7, 9 (42 examples)
- Test: pages 6, 8, 10 (42 examples)

Each example has one `as_captured` image and eight simulated degradation variants. **Only `as_captured` images are real source captures; the other conditions are synthetic augmentations.** Do not count augmented variants as independently printed-and-photographed labels.

The assignment's requirement for at least 30 independently printed and photographed labels is not satisfied by this dataset alone. Collect and evaluate a separate real-photo set before claiming compliance.

## Environment

Use Python 3.11 in a virtual environment. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the dataset archive is supplied separately, extract/copy it so that `data/external_kaggle/labels.csv` and `metadata.csv` exist.

## Training and evaluation

Train using the project script:

```powershell
python -m scripts.train --epochs 30 --batch-size 4 --lr 0.0005
```

Evaluate the original captured test images:

```powershell
python -m scripts.evaluate_dataset --condition as_captured --batch-size 4
```

Diagnostic scripts are available in `scripts/`. Run commands from the repository root with the virtual environment activated.

## Current measured results (development run, 20 Dec 2026)

| Experiment | Result |
|---|---:|
| Four-example training memorization diagnostic | 4/4 exact after 300 steps |
| Four-example checkpoint on 42 unseen validation images | 0/42 exact |
| Earlier baseline checkpoint on 42 test images | 0/42 exact |
| All-degradation training run on 42 validation images | 0/42 exact |

The four-example result demonstrates memorization, not generalization. The evaluated checkpoints also showed blank-dominant CTC predictions in diagnostics. These results indicate substantial overfitting / decoding or sequence-learning failure. The project is a prototype and **must not be represented as achieving successful recognition accuracy**.

Metrics are specific to the recorded development runs and should be regenerated when the code, data, or checkpoint changes.

## Important limitations and next work

1. Improve generalization with more independent printed/photo examples and controlled capture variation.
2. Inspect glyph crops, alignment, preprocessing polarity, and class balance.
3. Evaluate per-glyph accuracy, sequence edit distance, exact match, and error categories.
4. Implement and evaluate full-label localization separately from cropped-image recognition.
5. Verify leading-zero handling and long-number decoding with dedicated unit tests.
6. Test barcode preservation/scannability independently if the full parcel-label workflow is implemented.

## Gole Number System attribution and licence

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in

Licence: https://www.esetu.in/gole-number-system/licence

Review the licence before redistribution, model training for commercial use, or commercial deployment. The supplied community licence has conditions and is not an unrestricted open-source licence. Do not modify or redistribute the official glyph artwork, mappings, or rules contrary to its terms.

Dataset citation:

eSetu Solutions Pvt. Ltd. (2026). *Gole Numerals Dataset (v1).* Kaggle. https://www.kaggle.com/datasets/esetusolutions/gole-numerals-dataset

Background paper:

Revelly, R. (2025). *Rise of the Gole Number System.* Indian Journal of Advanced Mathematics (IJAM), 5(1). https://doi.org/10.54105/ijam.A1194.05010425

## AI assistance disclosure

AI tools were used to assist with coding, debugging, documentation, and experiment interpretation. The implementation, results, limitations, and any submitted claims should be independently reviewed and verified by the project author.
