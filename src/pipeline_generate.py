#!/usr/bin/env python
"""Unified inference pipeline for end-to-end routed ablation (N=200) and content-controlled
forced-style controllability (40 source sketches x 4 styles = 160)."""
import argparse, csv, re, time
from pathlib import Path
import cv2, numpy as np, torch, open_clip
import torch.nn.functional as F
from PIL import Image
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
from omegaconf import OmegaConf

STYLE_STRIP = re.compile(
    r"\b(cyberpunk|anime|oil painting|oil paint|octane render|3d render|3d|"
    r"unreal engine|watercolou?r|cel[\s-]?shad(ed|ing)|manga|cgi|render(ed|ing)?)\b", re.I)


def strip_style_prompt(caption: str) -> str:
    c = re.sub(r"^in\s+\w+\s+style,\s*", "", caption or "", flags=re.I)
    c = STYLE_STRIP.sub("", c)
    c = re.sub(r"\s*,(\s*,)+", ",", c)
    c = re.sub(r"\s+", " ", c).strip(" ,")
    return c or "an artwork"


def make_canny(img: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    edges = cv2.Canny(np.array(img.convert("RGB")), low, high)
    return Image.fromarray(np.stack([edges, edges, edges], axis=-1))


class RAGDiffusionPipeline:
    def __init__(self, cfg, device="cuda"):
        self.cfg = cfg
        self.device = device
        self.styles = list(cfg.styles)
        self.tokens = dict(cfg.neutral_tokens)
        cn = ControlNetModel.from_pretrained(cfg.controlnet_canny, torch_dtype=torch.float16, variant="fp16")
        self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            cfg.sdxl_base, controlnet=cn, torch_dtype=torch.float16, variant="fp16").to(device)
        self.pipe.set_progress_bar_config(disable=True)
        root = Path(cfg.project_root)
        for s in self.styles:
            wdir = root / "loras/weights" / s
            self.pipe.load_lora_weights(str(wdir), weight_name="pytorch_lora_weights.safetensors", adapter_name=s)
        self.router = torch.load(root / "loras/rag_router.pt", map_location="cpu")
        self.clip_m, _, self.clip_pre = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
        self.clip_m.eval().to(device)

    @torch.no_grad()
    def route(self, sketch_img: Image.Image):
        x = self.clip_pre(sketch_img.convert("RGB")).unsqueeze(0).to(self.device)
        z_q = F.normalize(self.clip_m.encode_image(x)[0].cpu(), dim=-1)
        bank = self.router["bank_sk"]
        vals, idx = torch.topk(z_q @ bank.T, k=int(self.router["K"]))
        alpha = torch.softmax(vals / float(self.router["tau"]), dim=0)
        z_bar = F.normalize((alpha[:, None] * bank[idx]).sum(dim=0), dim=-1)
        p_rag = torch.softmax(self.router["W_rag"] @ torch.cat([z_q, z_bar], 0) + self.router["b_rag"], dim=0).tolist()
        p_lin = torch.softmax(self.router["W_lin"] @ z_q + self.router["b_lin"], dim=0).tolist()
        return sorted(zip(self.styles, p_rag), key=lambda t: -t[1]), sorted(zip(self.styles, p_lin), key=lambda t: -t[1])

    def generate(self, prompt: str, sketch_img: Image.Image, lora_weights: dict,
                 cond_scale: float = 0.7, use_control: bool = True, seed: int = 42):
        t0 = time.time()
        if not lora_weights:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            names = list(lora_weights.keys())
            self.pipe.set_adapters(names, [lora_weights[k] for k in names])
        if self.device == "cuda":
            torch.cuda.synchronize()
        switch_ms = (time.time() - t0) * 1000
        ctrl = make_canny(sketch_img) if use_control else Image.new("RGB", (int(self.cfg.image_size), int(self.cfg.image_size)))
        g = torch.Generator(self.device).manual_seed(seed)
        t1 = time.time()
        img = self.pipe(prompt=prompt, image=ctrl,
                        controlnet_conditioning_scale=cond_scale if use_control else 0.0,
                        num_inference_steps=int(self.cfg.num_inference_steps),
                        guidance_scale=float(self.cfg.guidance_scale), generator=g).images[0]
        if self.device == "cuda":
            torch.cuda.synchronize()
        return img, switch_ms, time.time() - t1


def main(cfg, args):
    root = Path(cfg.project_root)
    engine = RAGDiffusionPipeline(cfg)
    te_rows = [r for r in csv.DictReader(open(root / "data/manifest.csv")) if r["split"] == "test"]
    out_root = root / "outputs" / args.task
    out_root.mkdir(parents=True, exist_ok=True)
    scale = float(args.lora_scale)

    if args.task == "ablation":
        modes = ["b0_zeroshot", "b1_ctrlnet", "b2_static", "b3_lin_t1", "ours_rag_t1", "ours_rag_t2", "oracle_gt"]
        with open(out_root / "results.csv", "w", newline="") as fout:
            w = csv.DictWriter(fout, fieldnames=["stem", "gen_path", "mode", "true_style", "routed_top1", "prompt", "sketch_path", "switch_ms", "gen_s"])
            w.writeheader()
            for r in te_rows:
                stem = Path(r["path"]).stem
                sk_rel = f"data/sketches/{r['style']}/{stem}.png"
                sk_img = Image.open(root / sk_rel)
                prompt = strip_style_prompt(r.get("caption", ""))
                rag_r, lin_r = engine.route(sk_img)
                r1, p1 = rag_r[0]; r2, p2 = rag_r[1]
                w1, w2 = p1 / (p1 + p2), p2 / (p1 + p2)
                l1 = lin_r[0][0]
                for mode in modes:
                    if mode in ("b0_zeroshot", "b1_ctrlnet"):
                        lw, mp, top1 = {}, prompt, ""
                    elif mode == "b2_static":
                        st = cfg.static_style
                        lw, mp, top1 = {st: scale}, f"in {engine.tokens[st]} style, {prompt}", st
                    elif mode == "b3_lin_t1":
                        lw, mp, top1 = {l1: scale}, f"in {engine.tokens[l1]} style, {prompt}", l1
                    elif mode == "ours_rag_t1":
                        lw, mp, top1 = {r1: scale}, f"in {engine.tokens[r1]} style, {prompt}", r1
                    elif mode == "ours_rag_t2":
                        lw = {r1: w1 * scale, r2: w2 * scale}
                        mp = (f"in {engine.tokens[r1]} and {engine.tokens[r2]} style, {prompt}"
                              if w2 >= float(cfg.dual_trigger_threshold) else f"in {engine.tokens[r1]} style, {prompt}")
                        top1 = r1
                    else:
                        gt = r["style"]
                        lw, mp, top1 = {gt: scale}, f"in {engine.tokens[gt]} style, {prompt}", gt
                    img, sw, gs = engine.generate(mp, sk_img, lw, cond_scale=args.cond_scale, use_control=(mode != "b0_zeroshot"), seed=args.seed)
                    (out_root / mode).mkdir(parents=True, exist_ok=True)
                    opath = out_root / mode / f"{stem}.png"
                    img.save(opath)
                    w.writerow({"stem": stem, "gen_path": str(opath.relative_to(root)), "mode": mode,
                                "true_style": r["style"], "routed_top1": top1, "prompt": prompt,
                                "sketch_path": sk_rel, "switch_ms": round(sw, 2), "gen_s": round(gs, 2)})
    else:
        byst = {}
        for r in te_rows:
            byst.setdefault(r["style"], []).append(r)
        srcs = [r for s in cfg.styles for r in byst[s][:10]]
        tag = f"c{str(args.cond_scale).replace('.', '')}_{args.ctrl_mode}_s{args.seed}"
        tdir = out_root / tag
        tdir.mkdir(parents=True, exist_ok=True)
        with open(tdir / "results.csv", "w", newline="") as fout:
            w = csv.DictWriter(fout, fieldnames=["stem", "gen_path", "src_style", "forced_style", "prompt", "sketch_path"])
            w.writeheader()
            for r in srcs:
                stem = Path(r["path"]).stem
                sk_rel = f"data/sketches/{r['style']}/{stem}.png"
                sk_img = Image.open(root / sk_rel)
                prompt = strip_style_prompt(r.get("caption", ""))
                for fs in cfg.styles:
                    if args.ctrl_mode == "prompt_only":
                        lw, mp = {}, f"in {engine.tokens[fs]} style, {prompt}"
                    elif args.ctrl_mode == "no_trigger":
                        lw, mp = {fs: scale}, prompt
                    else:
                        lw, mp = {fs: scale}, f"in {engine.tokens[fs]} style, {prompt}"
                    img, _, _ = engine.generate(mp, sk_img, lw, cond_scale=args.cond_scale, use_control=True, seed=args.seed)
                    (tdir / fs).mkdir(parents=True, exist_ok=True)
                    opath = tdir / fs / f"{stem}.png"
                    img.save(opath)
                    w.writerow({"stem": stem, "gen_path": str(opath.relative_to(root)),
                                "src_style": r["style"], "forced_style": fs, "prompt": prompt, "sketch_path": sk_rel})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--task", choices=["ablation", "controllability"], default="ablation")
    ap.add_argument("--ctrl_mode", choices=["lora_trigger", "prompt_only", "no_trigger"], default="lora_trigger")
    ap.add_argument("--cond_scale", type=float, default=0.7)
    ap.add_argument("--lora_scale", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(OmegaConf.load(a.config), a)
