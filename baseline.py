import torch
import torch.nn as nn
from torchvision import models, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def to_tensor(imgs):
    return torch.stack([tf(im.convert("RGB")) for im in imgs])


def finetune(imgs, labels, num_classes, epochs=30, lr=3e-4, bs=32):
    """fine-tune a pretrained resnet18 on a few labelled PIL images"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device).train()
    x = to_tensor(imgs)
    y = torch.tensor(labels)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            loss = loss_fn(model(x[idx].to(device)), y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % 10 == 0:
            print("epoch", ep + 1, "loss", round(loss.item(), 3))
    return model


def predict(model, imgs):
    model.eval()
    preds = []
    with torch.no_grad():
        # convert in chunks so 2000 test images never sit in memory as tensors at once
        for i in range(0, len(imgs), 100):
            x = to_tensor(imgs[i:i + 100]).to(device)
            preds.append(model(x).argmax(1).cpu())
    return torch.cat(preds).numpy()


def resnet_feats(imgs):
    """plain ImageNet resnet18 embeddings (512-d, normalized), used in the ablations"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 100):
            f = model(to_tensor(imgs[i:i + 100]).to(device))
            out.append((f / f.norm(dim=-1, keepdim=True)).cpu())
    return torch.cat(out).numpy()
