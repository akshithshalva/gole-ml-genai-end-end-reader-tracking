from pathlib import Path
import gradio as gr
import numpy as np
import torch
from src.gole_reader.dataset import _read_image
from src.gole_reader.model import load_model, ctc_greedy_decode

MODEL=Path("models/gole_crnn.pt")
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

def run(image):
    if image is None: return "Upload a tightly cropped Gole number image."
    if not MODEL.exists(): return "Model missing. Train it first using scripts/train.py."
    try:
        # The Kaggle benchmark provides number crops, not full parcel-label bounding boxes.
        import cv2
        rgb=np.asarray(image).astype(np.uint8)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        # Reuse the training image preprocessing without writing a temporary file.
        h,w=gray.shape; new_w=max(32,int(round(w*64/h)))
        resized=cv2.resize(gray,(new_w,64),interpolation=cv2.INTER_AREA)
        tensor=torch.from_numpy(((255.0-resized.astype(np.float32))/255.0)).unsqueeze(0).unsqueeze(0)
        model=load_model(MODEL,DEVICE)
        with torch.no_grad():
            log_probs=model(tensor.to(DEVICE))
            ids=ctc_greedy_decode(log_probs)[0]
        if not ids: return "No Gole glyph sequence recognised. Try a clearer, tightly cropped image."
        padded="".join(f"{i:02d}" for i in ids)
        return (f"Recognised Gole pairs: {' '.join(f'{i:02d}' for i in ids)}\n"
                f"Zero-padded decimal representation: {padded}\n"
                "REVIEW REQUIRED: verify the original identifier length and every digit before use.")
    except Exception as exc:
        return f"READ FAILED — do not use this result. Details: {exc}"

with gr.Blocks(title="Gole Number Reader") as demo:
    gr.Markdown("# Gole Number Reader\nUpload a **cropped Gole number region**. This model does not yet detect the Gole field from an entire parcel label; barcode pixels are not modified.")
    image=gr.Image(type="numpy",label="Cropped Gole number")
    button=gr.Button("Recognise Gole number")
    output=gr.Textbox(label="Recognition result",lines=5)
    button.click(run,[image],[output])

demo.launch()
