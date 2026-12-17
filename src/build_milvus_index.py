#!/usr/bin/env python
"""Build the offline Milvus HNSW inner-product sketch index using CLIP ViT-L/14."""
import argparse, csv
from pathlib import Path
import torch, open_clip
from PIL import Image
from pymilvus import MilvusClient, DataType
from omegaconf import OmegaConf


def main(cfg):
    root = Path(cfg.project_root)
    rows = [r for r in csv.DictReader(open(root / "data/manifest.csv")) if r["split"] == "train"]
    sk_paths = [root / "data/sketches" / r["style"] / f"{Path(r['path']).stem}.png" for r in rows]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
    model.eval().to(device)

    feats = []
    for i in range(0, len(sk_paths), 64):
        batch = [pre(Image.open(p).convert("RGB")) for p in sk_paths[i:i + 64]]
        with torch.no_grad():
            f = model.encode_image(torch.stack(batch).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu())
    embs = torch.cat(feats, dim=0).numpy()

    Path(cfg.milvus_uri).parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(uri=str(cfg.milvus_uri))
    coll = cfg.sketch_collection
    if client.has_collection(coll):
        client.drop_collection(coll)

    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=int(cfg.embed_dim))
    schema.add_field("style", DataType.VARCHAR, max_length=64)
    schema.add_field("path", DataType.VARCHAR, max_length=256)

    idx = client.prepare_index_params()
    idx.add_index(field_name="embedding", index_type="HNSW", metric_type="IP",
                  params={"M": 16, "efConstruction": 200})
    client.create_collection(coll, schema=schema, index_params=idx)

    data = [{"embedding": embs[i].tolist(), "style": rows[i]["style"],
             "path": str(sk_paths[i].relative_to(root))} for i in range(len(rows))]
    client.insert(coll, data)
    print(f"Indexed {len(data)} training sketches into Milvus collection '{coll}' ({cfg.milvus_uri}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(OmegaConf.load(ap.parse_args().config))
