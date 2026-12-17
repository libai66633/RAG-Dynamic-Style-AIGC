#!/usr/bin/env python
"""Train the Retrieval-Augmented Style Gate:
  N_K = top-K nearest training sketches (inner product),
  z_bar = normalize(sum_{i in N_K} softmax(<z_q, z_i> / tau) * z_i),
  g = softmax(W_q z_q + W_r z_bar + b_g).
Includes leak-free leave-one-out training retrieval and prompt-grouped 5-fold CV."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import binomtest
import torch, open_clip
from PIL import Image
from omegaconf import OmegaConf


def encode_sketches(model, pre, paths, device, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        b = [pre(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]
        with torch.no_grad():
            f = model.encode_image(torch.stack(b).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
        out.append(f.cpu().numpy().astype(np.float64))
    return np.vstack(out)


def retrieve_prototype(Q, Bank, K=10, tau=0.07, exclude_self=False):
    sim = Q @ Bank.T
    if exclude_self:
        sim = sim.copy()
        np.fill_diagonal(sim, -1e9)
    idx = np.argpartition(-sim, kth=K - 1, axis=1)[:, :K]
    row_i = np.arange(Q.shape[0])[:, None]
    vals = sim[row_i, idx]
    order = np.argsort(-vals, axis=1)
    idx, vals = idx[row_i, order], vals[row_i, order]
    alpha = softmax(vals / tau, axis=1)
    z_bar = np.einsum("nk,nkd->nd", alpha, Bank[idx])
    z_bar /= np.clip(np.linalg.norm(z_bar, axis=1, keepdims=True), 1e-12, None)
    return z_bar


def fit_logreg(X, y, n_classes, reg=1e-4):
    N, D = X.shape
    Y = np.eye(n_classes)[y]

    def fg(params):
        W = params[:D * n_classes].reshape(D, n_classes)
        b = params[D * n_classes:]
        probs = softmax(X @ W + b, axis=1)
        loss = -np.mean(np.sum(Y * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)) + 0.5 * reg * np.sum(W * W)
        diff = (probs - Y) / N
        return loss, np.concatenate([(X.T @ diff + reg * W).ravel(), diff.sum(axis=0)])

    res = minimize(fg, np.zeros(D * n_classes + n_classes), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x[:D * n_classes].reshape(D, n_classes), res.x[D * n_classes:]


def main(cfg):
    root = Path(cfg.project_root)
    styles = list(cfg.styles)
    s2i = {s: i for i, s in enumerate(styles)}
    rows = list(csv.DictReader(open(root / "data/manifest.csv")))
    tr_rows = [r for r in rows if r["split"] == "train"]
    te_rows = [r for r in rows if r["split"] == "test"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
    model.eval().to(device)

    Xtr = encode_sketches(model, pre, [root / f"data/sketches/{r['style']}/{Path(r['path']).stem}.png" for r in tr_rows], device)
    Xte = encode_sketches(model, pre, [root / f"data/sketches/{r['style']}/{Path(r['path']).stem}.png" for r in te_rows], device)
    ytr = np.array([s2i[r["style"]] for r in tr_rows])
    yte = np.array([s2i[r["style"]] for r in te_rows])

    K, tau, reg = int(cfg.retrieval_topk), float(cfg.retrieval_tau), float(cfg.router_l2_reg)
    g = torch.Generator().manual_seed(int(cfg.seed))
    perm = torch.randperm(len(Xtr), generator=g).numpy()
    tr_idx, va_idx = perm[:800], perm[800:]

    z_bar_tr = retrieve_prototype(Xtr[tr_idx], Xtr[tr_idx], K=K, tau=tau, exclude_self=True)
    z_bar_te = retrieve_prototype(Xte, Xtr, K=K, tau=tau, exclude_self=False)
    W_rag, b_rag = fit_logreg(np.hstack([Xtr[tr_idx], z_bar_tr]), ytr[tr_idx], len(styles), reg=reg)
    W_lin, b_lin = fit_logreg(Xtr[tr_idx], ytr[tr_idx], len(styles), reg=reg)

    acc_rag = float(((np.hstack([Xte, z_bar_te]) @ W_rag + b_rag).argmax(1) == yte).mean())
    acc_lin = float(((Xte @ W_lin + b_lin).argmax(1) == yte).mean())
    print(f"Held-out Test (N={len(yte)}): Query-Only Linear={acc_lin*100:.1f}% | RAG Gate={acc_rag*100:.1f}%")

    # Prompt-grouped 5-fold CV (zero caption overlap across folds)
    Xall = np.vstack([Xtr, Xte])
    yall = np.concatenate([ytr, yte])
    caps = [r["caption"].strip().lower() for r in tr_rows + te_rows]
    uniq = sorted(set(caps))
    rng = np.random.default_rng(int(cfg.seed))
    c2f = {c: i % 5 for i, c in enumerate(rng.permutation(uniq))}
    folds = np.array([c2f[c] for c in caps])

    p_lin_oof = np.zeros(len(yall), dtype=int)
    p_rag_oof = np.zeros(len(yall), dtype=int)
    for f in range(5):
        va, tr = (folds == f), (folds != f)
        Wl, bl = fit_logreg(Xall[tr], yall[tr], len(styles), reg=reg)
        p_lin_oof[va] = (Xall[va] @ Wl + bl).argmax(1)
        zt = retrieve_prototype(Xall[tr], Xall[tr], K=K, tau=tau, exclude_self=True)
        zv = retrieve_prototype(Xall[va], Xall[tr], K=K, tau=tau, exclude_self=False)
        Wr, br = fit_logreg(np.hstack([Xall[tr], zt]), yall[tr], len(styles), reg=reg)
        p_rag_oof[va] = (np.hstack([Xall[va], zv]) @ Wr + br).argmax(1)

    b_win = int(((p_rag_oof == yall) & (p_lin_oof != yall)).sum())
    c_win = int(((p_rag_oof != yall) & (p_lin_oof == yall)).sum())
    pval = float(binomtest(min(b_win, c_win), b_win + c_win, 0.5).pvalue)
    print(f"Prompt-Grouped 5-Fold CV (N={len(yall)}): Linear={(p_lin_oof==yall).mean()*100:.2f}% | RAG={(p_rag_oof==yall).mean()*100:.2f}% (McNemar {b_win}/{c_win}, p={pval:.4g})")

    out_pt = root / "loras/rag_router.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "styles": styles, "K": K, "tau": tau, "reg": reg,
        "W_rag": torch.tensor(W_rag.T, dtype=torch.float32),
        "b_rag": torch.tensor(b_rag, dtype=torch.float32),
        "W_lin": torch.tensor(W_lin.T, dtype=torch.float32),
        "b_lin": torch.tensor(b_lin, dtype=torch.float32),
        "bank_sk": torch.tensor(Xtr, dtype=torch.float32),
    }, out_pt)
    print(f"Saved RAG router checkpoint -> {out_pt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(OmegaConf.load(ap.parse_args().config))
