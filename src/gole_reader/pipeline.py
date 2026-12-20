from pathlib import Path
import cv2, numpy as np, torch
from .detection import detect_gole_region, segment_glyphs
from .model import load_model
from .decoder import decode_tracking_id

ROOT=Path(__file__).resolve().parents[2]

def predict_image(image: np.ndarray, model_path: str|Path, expected_digits: int|None=None):
    region,bbox,detector=detect_gole_region(image)
    glyphs,boxes=segment_glyphs(region)
    model=load_model(model_path, 'cuda' if torch.cuda.is_available() else 'cpu')
    device=next(model.parameters()).device
    batch=torch.tensor(np.stack(glyphs)[:,None].astype(np.float32)/255.0).to(device)
    with torch.no_grad():
        logits=model(batch); probs=torch.softmax(logits,dim=1); conf,ids=probs.max(1)
    labels=[f'{int(i):02d}' for i in ids.cpu().tolist()]
    decoded=decode_tracking_id(labels,expected_digits=expected_digits)
    return {'tracking_number':decoded.tracking_number,'padded_number':decoded.padded_number,
            'pairs':labels,'confidence':[round(float(x),4) for x in conf.cpu()],
            'region_bbox':bbox,'detector':detector,'glyph_count':len(glyphs)}
