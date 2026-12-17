# Retrieval-Augmented Diffusion with Dynamic Style Adaptation for Controllable New-Media AIGC

Official reference implementation, configuration files, evaluation scripts, and DiffusionDB dataset split manifests for the manuscript *"Retrieval-Augmented Diffusion with Dynamic Style Adaptation for Controllable New-Media AIGC"* (*Discover Computing*, Springer Nature).

## Key Features

- **Same-Modality Sketch Retrieval + Retrieval-Augmented Gating**: Encodes query sketches with CLIP ViT-L/14, retrieves top-$K$ ($K=10$) sketch neighbors from a Milvus HNSW inner-product index to form a similarity-weighted neighbor prototype $\bar{z}_{\mathcal{N}_K}$, and predicts normalized style-expert weights via
  $$g = \mathrm{softmax}(W_q z_q + W_r \bar{z}_{\mathcal{N}_K} + b_g).$$
- **Prompt-Confound-Free Neutral-Token Style LoRAs**: Trains rank-32 SDXL UNet LoRA experts on visually purified DiffusionDB subsets using aggressively style-stripped captions paired with semantically neutral trigger tokens (`zwxaa`, `zwxbb`, `zwxcc`, `zwxdd`), isolating LoRA weight effects from base SDXL English prompt priors.
- **Structure-Decoupled Multi-LoRA Serving**: Combines Canny ControlNet ($\lambda \in [0, 1]$) with resident multi-LoRA dynamic fusion (`diffusers` `set_adapters`) inside a single 24 GB GPU (`9.29 GB` resident, `13.31 GB` peak VRAM, `259.9 ± 47.1 ms` top-2 fusion vs `5.04 ± 0.25 s` full checkpoint reload).
- **Dual-Backbone Disjoint Evaluation & Statistical Rigor**: Evaluates structural fidelity (Edge-SSIM and 2 px tolerance Edge-F1) and style controllability using strictly disjoint CLIP ViT-L/14 and non-CLIP ImageNet ResNet-50 classifiers, zero-shot CLIP, 3-seed variance, 95% confidence intervals, and paired Wilcoxon / McNemar tests.

## Repository Structure

```text
.
├── config.yaml                                  # Default paths and hyperparameters
├── requirements.txt                             # Reproducible Python dependencies
├── LICENSE                                      # MIT License
├── data_splits/
│   ├── benchmark_manifest_1200.csv              # 1,000 train + 200 held-out test DiffusionDB items
│   ├── disjoint_classifier_manifest_800.csv     # 800 strictly disjoint real images (200/style)
│   └── neutral_tokens.json                      # Neutral style trigger token map
└── src/
    ├── dataset_prepare.py                       # DiffusionDB filtering, PidiNet sketches, clean captions
    ├── build_milvus_index.py                    # Offline CLIP ViT-L/14 Milvus HNSW sketch index
    ├── train_rag_router.py                      # Retrieval-augmented gate + prompt-grouped 5-fold CV
    ├── pipeline_generate.py                     # Unified ablation & content-controlled generation
    ├── evaluate_all.py                          # Dual-backbone disjoint/in-domain + statistical tests
    └── bench_system.py                          # Latency, reload contrast, and VRAM benchmark
```

## Quick Start

1. **Install dependencies**:
   ```bash
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Prepare DiffusionDB benchmark & neutral-token captions**:
   Obtain the publicly available [DiffusionDB](https://poloclub.github.io/diffusiondb/) dataset (`diffusiondb-large-part-1`), configure paths in `config.yaml`, and run:
   ```bash
   python src/dataset_prepare.py --config config.yaml
   ```
3. **Train neutral-token SDXL LoRA experts (rank 32, 600 steps per style, Min-SNR $\gamma=5.0$, noise offset $0.05$)**:
   Use the standard Diffusers `train_text_to_image_lora_sdxl.py` script with the cleaned `metadata.jsonl` generated for each style.
4. **Build Milvus sketch index and train the Retrieval-Augmented Gate**:
   ```bash
   python src/build_milvus_index.py --config config.yaml
   python src/train_rag_router.py --config config.yaml
   ```
5. **Run unified evaluation & system benchmarks**:
   ```bash
   python src/pipeline_generate.py --config config.yaml --task ablation --cond_scale 0.7 --lora_scale 1.1
   python src/pipeline_generate.py --config config.yaml --task controllability --cond_scale 0.7 --lora_scale 1.1 --seed 42
   python src/evaluate_all.py --config config.yaml
   python src/bench_system.py --config config.yaml
   ```

## License

Released under the [MIT License](LICENSE). Dataset metadata references images from the publicly available DiffusionDB repository (CC0 1.0).
