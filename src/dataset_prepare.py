#!/usr/bin/env python
"""Prepare the DiffusionDB benchmark, PidiNet pseudo-sketches, and style-stripped
neutral-token LoRA training captions."""
import argparse, csv, io, json, re, shutil, zipfile
from pathlib import Path
import torch, open_clip
from PIL import Image
from omegaconf import OmegaConf

PATTERNS = {
    "cyberpunk":    r"cyberpunk",
    "anime":        r"\banime\b",
    "oil_painting": r"oil painting",
    "3d_render":    r"(octane render|3d render|unreal engine)",
}

STYLE_TEXT = {
    "cyberpunk":    "a cyberpunk style image, neon, futuristic",
    "anime":        "an anime style illustration, cel shaded",
    "oil_painting": "an oil painting with visible brush strokes",
    "3d_render":    "a 3d render, octane, cgi",
}

STRIP_PATTERNS = [
    r"\bin\s+(the\s+)?style\s+of\b[^,\.;]*",
    r"\bstyle\s+of\b[^,\.;]*",
    r"\bby\s+[a-z][a-z\s\.\-&]{1,40}(?=,|\.|$)",
    r"\b(cyberpunk\s*2\s*0\s*7\s*7|cyberpunk|cyber[\s-]?punk|synthwave|vaporwave|retrowave|steampunk|solarpunk)\b",
    r"\b(neon[\s-]?lit|neon\s+lights?|neon|glowing|bioluminescent|holographic|holograms?|blade\s+runner|shadowrun)\b",
    r"\b(sci\s*-\s*fi|sci[\s-]?fi|science\s+fiction|futuristic|dystopian|cybernetic|rtx|volume\s+light)\b",
    r"\b(anime|manga|cel[\s-]?shad(ed|ing)|waifu|kawaii|chibi|pixiv|danbooru|gelbooru|ghibli|studio\s+ghibli|copic|sketch|line\s*art)\b",
    r"\b(oil\s+paint(ing|ed)?|brush[\s-]?strokes?|impasto|watercolor|watercolour|gouache|acrylic|painterly|canvas|oil\s+on\s+canvas|impressionis[mt]|baroque|rococo|art\s*nouveau|fine\s+art|museum[\s-]?quality)\b",
    r"\b(3d\s*render(ed|ing)?|octane\s*render|octane|unreal\s*engine(\s*5)?|blender|cinema\s*4d|c4d|cgi|vray|ray[\s-]?tracing|lumen|3d|zbrush|maya|pixar|disney|isometric|clay\s*render|render(ed|ing)?)\b",
    r"\b(matte\s+painting|digital\s+(art|painting|illustration)|concept\s+art|illustration|artwork|painting|photograph|photography|photo|portrait\s+photography|film\s+still)\b",
    r"\b(trending\s+on\s+artstation|artstation|deviantart|cgsociety|behance|masterpiece|award[\s-]?winning|commission|contest\s+winner)\b",
    r"\b(hyper[\s-]?detailed|ultra[\s-]?detailed|intricate\s+details?|high\s+detail|detailed|hyper[\s-]?realistic|photorealistic|ultra[\s-]?realistic|realistic|sharp\s+focus|clear\s+focus|absolute\s+focus)\b",
    r"\b(4\s*k|8\s*k|hd|uhd|hdr|hq\s+scan|3\s*5\s*mm|cinematic\s+light(ing|ning)|dramatic\s+light(ing|ning)|atmospheric\s+light(ing|ning)|volumetric\s+light(ing|ning)|hard\s+lighting|soft\s+lighting|studio\s+lighting)\b",
]
COMPILED_STRIP = [re.compile(p, re.I) for p in STRIP_PATTERNS]


def clean_content_caption(caption: str, max_words: int = 14) -> str:
    """Strip style, artist, medium, and quality terms so LoRA learns pure visual style."""
    c = caption or ""
    c = re.sub(r"^in\s+\w+\s+style,\s*", "", c, flags=re.I)
    for rgx in COMPILED_STRIP:
        c = rgx.sub(" ", c)
    c = re.sub(r"[\[\]\(\)!:]+", " ", c)
    c = re.sub(r"\s*[,;\.]\s*([,;\.]\s*)+", ", ", c)
    c = re.sub(r"\s+", " ", c).strip(" ,.;:-")
    words = c.split()
    if len(words) > max_words:
        c = " ".join(words[:max_words]).strip(" ,.;:-")
    return c if len(c) >= 4 else "a scene"


def resize_center_crop(img: Image.Image, target: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = target / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    w, h = img.size
    left, top = (w - target) // 2, (h - target) // 2
    return img.crop((left, top, left + target, top + target))


def build_lora_training_folders(cfg):
    root = Path(cfg.project_root)
    rows = [r for r in csv.DictReader(open(root / "data/manifest.csv")) if r["split"] == "train"]
    by_style = {}
    for r in rows:
        by_style.setdefault(r["style"], []).append(r)

    for style in cfg.styles:
        tok = cfg.neutral_tokens[style]
        ddir = root / "loras/data" / style
        if ddir.exists():
            shutil.rmtree(ddir)
        ddir.mkdir(parents=True, exist_ok=True)
        meta = []
        for r in by_style[style]:
            src = root / r["path"]
            shutil.copy(src, ddir / src.name)
            cc = clean_content_caption(r.get("caption", ""))
            meta.append({"file_name": src.name, "text": f"in {tok} style, {cc}"})
        with open(ddir / "metadata.jsonl", "w", encoding="utf-8") as f:
            for m in meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"[{style} -> {tok}] wrote {len(meta)} training items to {ddir}")


def main(cfg):
    root = Path(cfg.project_root)
    manifest = root / "data/manifest.csv"
    if not manifest.exists():
        styles = list(cfg.styles)
        rgx = {s: re.compile(PATTERNS[s]) for s in styles}
        need = int(cfg.per_style_train) + int(cfg.per_style_test)
        cands = {s: [] for s in styles}
        for z in sorted(Path(cfg.diffusiondb_dir).glob("*/part-*.zip")):
            if all(len(v) >= need * 3 for v in cands.values()):
                break
            with zipfile.ZipFile(z) as zf:
                jn = [n for n in zf.namelist() if n.endswith(".json")]
                if not jn:
                    continue
                meta = json.loads(zf.read(jn[0]))
                for fn, m in meta.items():
                    p = (m.get("p") or "").lower()
                    hits = [s for s in styles if rgx[s].search(p)]
                    if len(hits) == 1 and len(cands[hits[0]]) < need * 3:
                        try:
                            cands[hits[0]].append((zf.read(fn), m.get("p")))
                        except KeyError:
                            pass
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, pre = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
        model.eval().to(device)
        tok = open_clip.get_tokenizer(cfg.clip_model)
        with torch.no_grad():
            tf = model.encode_text(tok([STYLE_TEXT[s] for s in styles]).to(device))
            tf = tf / tf.norm(dim=-1, keepdim=True)
        rows = []
        for si, s in enumerate(styles):
            keep = []
            for i in range(0, len(cands[s]), 64):
                batch = cands[s][i:i + 64]
                imgs = [(pre(Image.open(io.BytesIO(raw)).convert("RGB")), raw, pr) for raw, pr in batch]
                x = torch.stack([a[0] for a in imgs]).to(device)
                with torch.no_grad():
                    f = model.encode_image(x)
                    f = f / f.norm(dim=-1, keepdim=True)
                    sim = f @ tf.T
                for j, (_, raw, pr) in enumerate(imgs):
                    if sim[j].argmax().item() == si:
                        keep.append((sim[j, si].item(), raw, pr))
            keep.sort(key=lambda t: -t[0])
            (root / "data/ddb" / s).mkdir(parents=True, exist_ok=True)
            for i, (_, raw, pr) in enumerate(keep[:need]):
                im = resize_center_crop(Image.open(io.BytesIO(raw)), int(cfg.image_size))
                split = "train" if i < int(cfg.per_style_train) else "test"
                rel = f"data/ddb/{s}/{s}_{i:04d}.jpg"
                im.save(root / rel, quality=95)
                rows.append({"path": rel, "style": s, "split": split, "caption": re.sub(r"\s+", " ", pr or "").strip()[:200]})
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["path", "style", "split", "caption"])
            w.writeheader()
            w.writerows(rows)
        print(f"Saved benchmark manifest ({len(rows)} rows) -> {manifest}")

    build_lora_training_folders(cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(OmegaConf.load(ap.parse_args().config))
