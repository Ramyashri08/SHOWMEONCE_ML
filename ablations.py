import json
import os
import numpy as np
from benchmark import get_data, pick, ns, seeds, n_classes
from baseline import resnet_feats
from prototypes import build_protos


def cosine_acc(tr_f, tr_y, te_f, te_y):
    names, protos = build_protos(tr_f, tr_y)
    pred = np.array(names)[(te_f @ protos.T).argmax(1)]
    return float((pred == te_y).mean())


def euclid_acc(tr_f, tr_y, te_f, te_y):
    # build_protos normalizes the mean, and on unit vectors euclidean ranks exactly like cosine, so use the raw mean here
    protos = np.stack([tr_f[tr_y == c].mean(axis=0) for c in range(n_classes)])
    d = (te_f ** 2).sum(1)[:, None] - 2 * te_f @ protos.T + (protos ** 2).sum(1)[None]
    return float((d.argmin(1) == te_y).mean())


def get_resnet(seed, tr_imgs, te_imgs):
    path = f"results/cache_resnet_seed{seed}.npz"
    if os.path.exists(path):
        c = np.load(path)
        return c["tr"], c["te"]
    print("resnet embeddings for seed", seed)
    tr_f, te_f = resnet_feats(tr_imgs), resnet_feats(te_imgs)
    np.savez(path, tr=tr_f, te=te_f)
    return tr_f, te_f


if __name__ == "__main__":
    names = ["clip_cosine", "clip_euclidean", "resnet_cosine", "resnet_euclidean"]
    res = {"ns": ns}
    for k in names:
        res[k] = {str(n): [] for n in ns}

    for seed in seeds:
        tr_imgs, tr_y, te_imgs, te_y, clip_tr, clip_te = get_data(seed)
        res_tr, res_te = get_resnet(seed, tr_imgs, te_imgs)
        for n in ns:
            idx = pick(tr_y, n)
            for model, tr_f, te_f in [("clip", clip_tr, clip_te), ("resnet", res_tr, res_te)]:
                a = cosine_acc(tr_f[idx], tr_y[idx], te_f, te_y)
                b = euclid_acc(tr_f[idx], tr_y[idx], te_f, te_y)
                res[model + "_cosine"][str(n)].append(a)
                res[model + "_euclidean"][str(n)].append(b)
                print(f"seed {seed} n={n} {model}  cosine {a:.3f}  euclidean {b:.3f}")
        json.dump(res, open("results/ablations.json", "w"), indent=2)
