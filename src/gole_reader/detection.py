from __future__ import annotations
import cv2
import numpy as np


def detect_gole_region(image: np.ndarray):
    """OpenCV candidate detector: choose a compact text-like component group.

    Returns (crop, bbox, reason). It deliberately avoids barcode regions by rejecting
    very wide, dense horizontal line groups. This is a baseline, not a trained YOLO model.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 11)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    merged = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        ratio = cw / max(ch, 1)
        if area < 250 or ch < max(12, int(h * .012)):
            continue
        if ratio > 18 or cw > .75 * w:  # likely barcode / long address line
            continue
        if ratio < 1.0:
            continue
        candidates.append((area, x, y, cw, ch))
    if not candidates:
        raise RuntimeError('detection_miss: no plausible Gole-number region found')
    # Highest text-like component group; user can inspect the returned crop in Gradio.
    _, x, y, cw, ch = max(candidates, key=lambda z: z[0])
    pad_x, pad_y = int(cw * .08) + 4, int(ch * .35) + 4
    x0, y0 = max(0, x-pad_x), max(0, y-pad_y)
    x1, y1 = min(w, x+cw+pad_x), min(h, y+ch+pad_y)
    return gray[y0:y1, x0:x1], (x0, y0, x1-x0, y1-y0), 'opencv_contour_baseline'


def segment_glyphs(region: np.ndarray):
    """Connected-component segmentation, sorted left-to-right."""
    if region.ndim == 3:
        region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    H, W = bw.shape
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8 or h < max(5, H * .18) or w < 2:
            continue
        boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: b[0])
    if not boxes:
        raise RuntimeError('segmentation: no glyph components found')
    crops = []
    for x, y, w, h in boxes:
        crop = bw[y:y+h, x:x+w]
        side = max(w, h) + 12
        canvas = np.zeros((side, side), dtype=np.uint8)
        yy, xx = (side-h)//2, (side-w)//2
        canvas[yy:yy+h, xx:xx+w] = crop
        crops.append(cv2.resize(canvas, (64, 64), interpolation=cv2.INTER_AREA))
    return crops, boxes
