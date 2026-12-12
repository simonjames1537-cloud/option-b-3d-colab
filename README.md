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
- `results.json` (includes per-stage `stage_log` time/VRAM when upstream logging hooks apply), `meta.json`, `run.log`, `telemetry.jsonl`, preserved input copy

## Colab (recommended first)

Use a CUDA GPU runtime. The notebook clones this repo's runner files, installs deps, downloads the InstantMesh sample input, runs the pipeline, and exposes downloads.

For a low-risk smoke test:
- `instant-mesh-large.yaml`
- `view=6`, `diffusion_steps=75`
- `export_texmap=false`, `save_video=false` (enable after mesh smoke passes)
- The runner chunks the FlexiCubes weight MLP by default (`flexicubes_chunk=131072`), so `instant-mesh-large` fits a T4 without lowering `grid_res` (the unchunked upstream gather is a 15 GiB single allocation at `grid_res=128`).
- If VRAM is still tight, lower `flexicubes_chunk` to `65536` or `32768` first — it only bounds a temporary and does not change mesh quality.
- Only if that is not enough, set `grid_res=64` (`--grid-res 64` or `"grid_res": 64`) for ~8x less FlexiCubes memory at lower mesh detail.

Before spending a Colab run, verify the patches apply to the pinned upstream revision (no GPU needed):

```bash
python tools/kaggle_3d_multiview_bench/check_patches.py
```

It fetches the three patched upstream files, asserts all 8 patches apply idempotently, and proves the chunked math equals the upstream full-tensor math. Add `--repo path/to/InstantMesh` to check a local checkout instead.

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
- **FlexiCubes VRAM knob:** `flexicubes_chunk` (config) / `--flexicubes-chunk` (CLI) / `FC chunk` (notebook) sets cubes per weight-MLP chunk, passed to the patched decoder as `OPTION_B_FLEXICUBES_CHUNK`. Default `131072` ≈ 1 GiB temporary at `grid_res=128`; valid range 4096–1048576.
- **Texture export** (`--export_texmap`) can be slow (UV unwrapping). **Video** uses extra rendering time.
- Compare against the Option A TripoSR baseline on the same input before claiming quality improvement.
