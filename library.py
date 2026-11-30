import os
import shutil
import numpy as np
import yaml
from embedder import embed

cfg = yaml.safe_load(open("config.yaml"))
lib = cfg["library_dir"]


def add_examples(name, imgs):
    d = os.path.join(lib, name.strip())
    os.makedirs(d, exist_ok=True)
    feats = embed(imgs)
    path = os.path.join(d, "embeddings.npy")
    start = 0
    if os.path.exists(path):
        old = np.load(path)
        start = len(old)
        feats = np.concatenate([old, feats])
    np.save(path, feats)
    for i, im in enumerate(imgs):
        thumb = im.convert("RGB")
        thumb.thumbnail((160, 160))
        # png number = embedding row, so the app can show the closest example
        thumb.save(os.path.join(d, f"{start + i}.png"))
    print("saved", len(imgs), "examples for", name)


def load_library():
    """returns feats, labels and thumbnail paths, one entry per example"""
    feats, labels, thumbs = [], [], []
    if os.path.isdir(lib):
        for name in sorted(os.listdir(lib)):
            path = os.path.join(lib, name, "embeddings.npy")
            if not os.path.exists(path):
                continue
            f = np.load(path)
            feats.append(f)
            labels += [name] * len(f)
            thumbs += [os.path.join(lib, name, f"{i}.png") for i in range(len(f))]
    if len(feats) == 0:
        return np.zeros((0, 512)), [], []
    return np.concatenate(feats), labels, thumbs


def delete_class(name):
    shutil.rmtree(os.path.join(lib, name), ignore_errors=True)
    print("deleted", name)
