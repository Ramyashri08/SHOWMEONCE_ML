import json
import os
import numpy as np
import torch
from torchvision import datasets
from embedder import embed
from prototypes import build_protos
from baseline import finetune, predict

ns = [1, 3, 5, 10, 50]
seeds = [0, 1, 2]
n_classes = 20

os.makedirs("results", exist_ok=True)
train_set = datasets.CIFAR100("results/cifar", train=True, download=True)
test_set = datasets.CIFAR100("results/cifar", train=False, download=True)


def load_split(seed):
    """20 random classes, 50 train images each, and every test image of those classes (100 each = 2000)"""
    rng = np.random.RandomState(seed)
    classes = rng.choice(100, n_classes, replace=False)
    train_t = np.array(train_set.targets)
    test_t = np.array(test_set.targets)
    tr_idx, tr_y, te_idx, te_y = [], [], [], []
    for label, c in enumerate(classes):
        idx = rng.permutation(np.where(train_t == c)[0])[:max(ns)]
        tr_idx += list(idx)
        tr_y += [label] * len(idx)
        idx = np.where(test_t == c)[0]
        te_idx += list(idx)
        te_y += [label] * len(idx)
    tr_imgs = [train_set[i][0] for i in tr_idx]
    te_imgs = [test_set[i][0] for i in te_idx]
    return tr_imgs, np.array(tr_y), te_imgs, np.array(te_y)


def get_data(seed):
    tr_imgs, tr_y, te_imgs, te_y = load_split(seed)
    path = f"results/cache_seed{seed}.npz"
    if os.path.exists(path):
        c = np.load(path)
        tr_f, te_f = c["tr"], c["te"]
    else:
        print("embedding seed", seed)
        tr_f, te_f = embed(tr_imgs), embed(te_imgs)
        np.savez(path, tr=tr_f, te=te_f)
    return tr_imgs, tr_y, te_imgs, te_y, tr_f, te_f


def pick(y, n):
    """indices of the first n examples of every class"""
    return np.concatenate([np.where(y == c)[0][:n] for c in range(n_classes)])


if __name__ == "__main__":
    res = {"ns": ns, "prototype": {str(n): [] for n in ns}, "finetuned": {str(n): [] for n in ns}}
    for seed in seeds:
        torch.manual_seed(seed)
        tr_imgs, tr_y, te_imgs, te_y, tr_f, te_f = get_data(seed)
        for n in ns:
            idx = pick(tr_y, n)
            names, protos = build_protos(tr_f[idx], tr_y[idx])
            pred = np.array(names)[(te_f @ protos.T).argmax(1)]
            acc_p = float((pred == te_y).mean())

            model = finetune([tr_imgs[i] for i in idx], tr_y[idx].tolist(), n_classes)
            acc_f = float((predict(model, te_imgs) == te_y).mean())
            del model

            res["prototype"][str(n)].append(acc_p)
            res["finetuned"][str(n)].append(acc_f)
            print(f"seed {seed} n={n}  prototype {acc_p:.3f}  finetuned {acc_f:.3f}")
        # save after every seed so a Colab disconnect doesn't lose everything
        json.dump(res, open("results/benchmark.json", "w"), indent=2)
