import numpy as np
import yaml

cfg = yaml.safe_load(open("config.yaml"))


def build_protos(feats, labels):
    """feats: (n, d) normalized embeddings, labels: list of class names"""
    labels = np.array(labels)
    names = sorted(set(labels))
    protos = []
    for name in names:
        p = feats[labels == name].mean(axis=0)
        # the mean of unit vectors is shorter than 1, so normalize again
        protos.append(p / np.linalg.norm(p))
    return names, np.stack(protos)


def predict(feat, names, protos, threshold=None):
    """returns top-3 as [(name, similarity), ...] and the final label"""
    if threshold is None:
        threshold = cfg["unknown_threshold"]
    sims = protos @ feat
    top = np.argsort(sims)[::-1][:3]
    top3 = [(names[i], float(sims[i])) for i in top]
    # without a threshold the system would always name some class, even for a photo of something it was never taught
    label = top3[0][0] if top3[0][1] >= threshold else "unknown"
    return top3, label
