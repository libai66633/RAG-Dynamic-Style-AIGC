#!/usr/bin/env python
"""System serving latency, full-checkpoint reload baseline, and peak VRAM benchmark."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, open_clip
import torch.nn.functional as F
from PIL import Image
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
from omegaconf import OmegaConf


def stats(arr):
    a = np.asarray(arr, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "n": len(a)}


def main(cfg):
    root = Path(cfg.project_root)
    styles = list(cfg.styles)
    device = "cuda"

    reload_s = []
    for i in range(3):
        t0 = time.time()
        cn = ControlNetModel.from_pretrained(cfg.controlnet_canny, torch_dtype=torch.float16, variant="fp16")
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            cfg.sdxl_base, controlnet=cn, torch_dtype=torch.float16, variant="fp16").to(device)
        torch.cuda.synchronize()
        reload_s.append(time.time() - t0)
        if i < 2:
            del pipe, cn
            torch.cuda.empty_cache()

    pipe.set_progress_bar_config(disable=True)
    for s in styles:
        pipe.load_lora_weights(str(root / "loras/weights" / s),
                               weight_name="pytorch_lora_weights.safetensors", adapter_name=s)
    torch.cuda.synchronize()
    resident_gb = torch.cuda.memory_allocated() / (1024 ** 3)

    static_ms, dyn_ms = [], []
    for i in range(100):
        s1, s2 = styles[i % len(styles)], styles[(i + 1) % len(styles)]
        t0 = time.time()
        pipe.set_adapters([s1], [float(cfg.lora_scale)])
        torch.cuda.synchronize()
        static_ms.append((time.time() - t0) * 1000)

        t0 = time.time()
        pipe.set_adapters([s1, s2], [0.7 * float(cfg.lora_scale), 0.3 * float(cfg.lora_scale)])
        torch.cuda.synchronize()
        dyn_ms.append((time.time() - t0) * 1000)

    torch.cuda.reset_peak_memory_stats()
    ctrl_img = Image.new("RGB", (int(cfg.image_size), int(cfg.image_size)))
    e2e_s = []
    for i in range(15):
        t0 = time.time()
        pipe.set_adapters([styles[i % 4], styles[(i + 1) % 4]], [0.77, 0.33])
        _ = pipe(prompt=f"in {cfg.neutral_tokens[styles[0]]} style, a city street",
                 image=ctrl_img, controlnet_conditioning_scale=float(cfg.cond_scale),
                 num_inference_steps=int(cfg.num_inference_steps),
                 guidance_scale=float(cfg.guidance_scale),
                 generator=torch.Generator(device).manual_seed(i)).images[0]
        torch.cuda.synchronize()
        e2e_s.append(time.time() - t0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "resident_vram_gb": round(resident_gb, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "full_sdxl_reload_s": stats(reload_s),
        "static_lora_switch_ms": stats(static_ms),
        "dynamic_top2_fuse_ms": stats(dyn_ms),
        "e2e_gen_s": stats(e2e_s),
        "single_gpu_throughput_img_s": round(1.0 / float(np.mean(e2e_s)), 4),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(OmegaConf.load(ap.parse_args().config))
