# Option B — InstantMesh 3D Multiview Bench

Single-image-to-mesh pipeline for 3D **Option B** (multi-view / richer 3D). The runner wraps the official [InstantMesh](https://github.com/TencentARC/InstantMesh) CLI at a pinned upstream commit.

[![Open Option B directly in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonjames1537-cloud/option-b-3d-colab/blob/main/option_b_3d_colab.ipynb)

Pipeline: **image -> Zero123++ multiview generation -> InstantMesh sparse-view reconstruction -> OBJ mesh (+ optional texture map / turntable video)**.

> This is heavier than Option A (TripoSR). Expect higher VRAM/time and a more brittle dependency stack. Run stage-wise on a CUDA GPU (Colab T4/A100-class). Do not treat planning estimates as measured results.

## What it produces

Per run (`<work>/<job_id>/`):
- `instantmesh_output/<config>/images/<name>.png` — generated multiview image
- `instantmesh_output/<config>/meshes/<name>.obj` — reconstructed mesh (and `.mtl`/`.png` when texture export is enabled)
- `instantmesh_output/<config>/videos/<name>.mp4` — optional turntable preview
- `results.json`, `meta.json`, `run.log`, `telemetry.jsonl`, preserved input copy

## Colab (recommended first)

Use a CUDA GPU runtime. The notebook clones this repo's runner files, installs deps, downloads the InstantMesh sample input, runs the pipeline, and exposes downloads.

For a low-risk smoke test:
- `instant-mesh-large.yaml`
- `view=6`, `diffusion_steps=75`
- `export_texmap=false`, `save_video=false` (enable after mesh smoke passes)

## Local / manual run

```bash
python tools/kaggle_3d_multiview_bench/bench_3d_asset.py \
  --input-image path/to/object.png \
  --work outputs/3d_assets/option_b_3d_asset
```

Validate only (no clone/model run):

```bash
python tools/kaggle_3d_multiview_bench/bench_3d_asset.py \
  --input-image path/to/object.png \
  --validate-only
```

## Important notes

- **Upstream pinned:** `TencentARC/InstantMesh` @ `08822c52fdc399b93ea00e4fa9e596344ed52ccc` (Apache-2.0 repo license; review model/weight/dependency licenses before commercial use).
- **Models downloaded at runtime:** Zero123++ (`sudo-ai/zero123plus-v1.2`) + InstantMesh weights from Hugging Face (`TencentARC/InstantMesh`) unless already cached.
- **CUDA required by default.** CPU is exposed as an explicit override but is expected to be impractical.
- **Texture export** (`--export_texmap`) can be slow (UV unwrapping). **Video** uses extra rendering time.
- Compare against the Option A TripoSR baseline on the same input before claiming quality improvement.
