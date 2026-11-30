import numpy as np
import torch
import yaml
from transformers import CLIPModel, CLIPProcessor

cfg = yaml.safe_load(open("config.yaml"))
device = "cuda" if torch.cuda.is_available() else "cpu"

_model = None
_processor = None


def load_clip():
    global _model, _processor
    if _model is None:
        print("loading CLIP on", device)
        _model = CLIPModel.from_pretrained(cfg["model_name"]).to(device).eval()
        _processor = CLIPProcessor.from_pretrained(cfg["model_name"])
    return _model, _processor


def embed(imgs):
    """imgs is a list of PIL images, returns an (n, 512) numpy array of unit vectors"""
    model, processor = load_clip()
    out = []
    bs = cfg["batch_size"]
    for i in range(0, len(imgs), bs):
        batch = [im.convert("RGB") for im in imgs[i:i + bs]]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs)
        # normalize so a dot product equals cosine similarity
        f = f / f.norm(dim=-1, keepdim=True)
        out.append(f.cpu().numpy())
    return np.concatenate(out)
