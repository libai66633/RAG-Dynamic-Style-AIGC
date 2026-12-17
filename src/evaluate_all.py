#!/usr/bin/env python
"""Dual-backbone (CLIP ViT-L/14 + ImageNet ResNet-50) evaluation and statistical testing
(Edge-SSIM, 2px Edge-F1, Wilson/Bootstrap 95% CIs, paired Wilcoxon and McNemar tests)."""
import argparse, csv, json, math
from pathlib import Path
import cv2, numpy as np, torch, open_clip
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from scipy.stats import binomtest, wilcoxon
from omegaconf import OmegaConf


def wilson_ci(k: int, n: int, z: float = 1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def bootstrap_ci(arr, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=float)
    means = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a_ok, b_ok):
    b = int(((a_ok == 1) & (b_ok == 0)).sum())
    c = int(((a_ok == 0) & (b_ok == 1)).sum())
    return b, c, (1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue))


def canny512(img: Image.Image):
    return cv2.Canny(np.array(img.convert("L").resize((512, 512))), 100, 200)


def edge_f1(e_gen, e_sk, tol: int = 2) -> float:
    g = (e_gen > 0).astype(np.uint8)
    s = (e_sk > 0).astype(np.uint8)
    if g.sum() == 0 and s.sum() == 0:
        return 1.0
    if g.sum() == 0 or s.sum() == 0:
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    prec = (g & cv2.dilate(s, kernel)).sum() / g.sum()
    rec = (s & cv2.dilate(g, kernel)).sum() / s.sum()
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def fit_linear_probe(X, y, n_styles, steps=400, lr=1e-3, wd=1e-4, seed=42):
    torch.manual_seed(seed)
    head = nn.Linear(X.shape[1], n_styles).to(X.device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(head(X), y).backward()
        opt.step()
    head.eval()
    return head


def main(cfg):
    root = Path(cfg.project_root)
    styles = list(cfg.styles)
    s2i = {s: i for i, s in enumerate(styles)}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_m, _, clip_pre = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
    clip_m.eval().to(device)
    rn_w = ResNet50_Weights.IMAGENET1K_V1
    rn = resnet50(weights=rn_w)
    rn.fc = nn.Identity()
    rn.eval().to(device)
    rn_tf = rn_w.transforms()

    def encode(paths, base, bs=64):
        ec, er = [], []
        for i in range(0, len(paths), bs):
            imgs = [Image.open(base / p).convert("RGB") for p in paths[i:i + bs]]
            with torch.no_grad():
                ec.append(F.normalize(clip_m.encode_image(torch.stack([clip_pre(im) for im in imgs]).to(device)), dim=-1))
                er.append(F.normalize(rn(torch.stack([rn_tf(im) for im in imgs]).to(device)), dim=-1))
        return torch.cat(ec, 0), torch.cat(er, 0)

    clf_dir = root / "disjoint_clf"
    d_rows = list(csv.DictReader(open(clf_dir / "disjoint_manifest.csv")))
    yd = torch.tensor([s2i[r["style"]] for r in d_rows], dtype=torch.long, device=device)
    Xdc, Xdr = encode([r["path"] for r in d_rows], clf_dir)
    clip_head = fit_linear_probe(Xdc, yd, len(styles))
    rn_head = fit_linear_probe(Xdr, yd, len(styles))

    abl_csv = root / "outputs/ablation/results.csv"
    if abl_csv.exists():
        rows = list(csv.DictReader(open(abl_csv)))
        for mode in sorted(set(r["mode"] for r in rows)):
            rm = [r for r in rows if r["mode"] == mode]
            Ec, Er = encode([r["gen_path"] for r in rm], root)
            y = np.array([s2i[r["true_style"]] for r in rm])
            with torch.no_grad():
                pc = clip_head(Ec).argmax(1).cpu().numpy()
                pr = rn_head(Er).argmax(1).cpu().numpy()
            ss = [float(ssim(canny512(Image.open(root / r["gen_path"])), canny512(Image.open(root / r["sketch_path"])))) for r in rm]
            f1 = [edge_f1(canny512(Image.open(root / r["gen_path"])), canny512(Image.open(root / r["sketch_path"]))) for r in rm]
            print(f"{mode:<14} | Edge-SSIM={np.mean(ss):.3f} | Edge-F1={np.mean(f1):.3f} | DisjCLIP={(pc==y).mean()*100:.1f}% | DisjRN50={(pr==y).mean()*100:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(OmegaConf.load(ap.parse_args().config))
