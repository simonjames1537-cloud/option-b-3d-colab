#!/usr/bin/env python3
"""Pre-flight check for the InstantMesh compatibility patches used by Option B 3D.

Burns no GPU time: it fetches the three upstream files the patcher touches at the
pinned revision (or reads a local checkout) and verifies that

  1. every patch applies to the real upstream source,
  2. a second pass is a no-op (the patches are idempotent), and
  3. the chunked FlexiCubes weight MLP is mathematically identical to the
     upstream full-tensor computation.

Usage (online):   python tools/kaggle_3d_multiview_bench/check_patches.py
       (offline): python tools/kaggle_3d_multiview_bench/check_patches.py --repo path/to/InstantMesh

Exit code 0 means the next Colab/Kaggle run will not fail in patch_instantmesh_compat().
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import urllib.request
from pathlib import Path

FILES = [
    "run.py",
    "src/models/encoder/dino.py",
    "src/models/renderer/synthesizer_mesh.py",
]
EXPECTED_PATCHES = [
    "trust_remote_code=True for Zero123++ pipeline",
    "weights_only=False for the Lightning reconstruction checkpoint",
    "free diffusion/rembg memory before reconstruction",
    "Transformers pruning-helper compatibility",
    "get_head_mask fallback for Transformers 5",
    "return_dict config property",
    "chunked FlexiCubes weight MLP (bounds the 15 GiB index_select)",
    "per-stage VRAM/timing log lines in run.py",
]


def load_bench():
    path = Path(__file__).resolve().parent / "bench_3d_asset.py"
    spec = importlib.util.spec_from_file_location("bench_3d_asset", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fetch_tree(bench, dest: Path) -> Path:
    url = f"https://raw.githubusercontent.com/TencentARC/InstantMesh/{bench.INSTANTMESH_COMMIT}/"
    for rel in FILES:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"  fetching {rel}", flush=True)
        try:
            with urllib.request.urlopen(url + rel, timeout=60) as response:
                target.write_bytes(response.read())
        except Exception as exc:  # noqa: BLE001 - surface any network error plainly
            raise SystemExit(f"ERROR: could not fetch {url + rel}: {exc}") from exc
    return dest


def numpy_equivalence_check() -> None:
    """Prove the chunked gather+MLP+concat equals the upstream full-tensor path."""
    try:
        import numpy as np
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit("ERROR: numpy is required for the equivalence check.") from exc

    rng = np.random.default_rng(0)
    points, triplane_dim, corners, out_dim = 97, 4, 8, 21
    cube_count = 53
    sampled = rng.standard_normal((1, points, 3 * triplane_dim)).astype(np.float32)
    indices = rng.integers(0, points, size=(cube_count, corners)).astype(np.int64)
    weights = rng.standard_normal((corners * 3 * triplane_dim, out_dim)).astype(np.float32)
    bias = rng.standard_normal((out_dim,)).astype(np.float32)

    def net_weight(rows):
        return np.tanh(rows @ weights + bias) * 0.1

    # Upstream: one gather, one reshape, one MLP call.
    full_features = sampled[0][indices.reshape(-1)].reshape(
        1, indices.shape[0], indices.shape[1] * sampled.shape[-1]
    )
    expected = net_weight(full_features)

    def run_chunked(chunk):
        collected = []
        for start in range(0, indices.shape[0], chunk):
            idx = indices[start:start + chunk]
            features = sampled[0][idx.reshape(-1)].reshape(
                1, idx.shape[0], idx.shape[-1] * sampled.shape[-1]
            )
            collected.append(net_weight(features))
        return np.concatenate(collected, axis=1)

    for chunk in (1, 7, 16, 64):
        actual = run_chunked(chunk)
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-6):
            raise SystemExit(f"ERROR: chunked FlexiCubes math differs from upstream at chunk={chunk}.")
    print("  chunked FlexiCubes math == upstream full-tensor math (chunks 1/7/16/64)", flush=True)


def check_patch_text(bench, repo: Path) -> None:
    text = (repo / "src/models/renderer/synthesizer_mesh.py").read_text(encoding="utf-8")
    if bench.OPTB_CHUNK_MARKER not in text:
        raise SystemExit("ERROR: chunk marker missing after patching synthesizer_mesh.py.")
    if bench._OPTB_CHUNK_TARGET.search(text):
        raise SystemExit("ERROR: the unchunked upstream index_select block is still present.")
    if "torch.cat(_optb_weights, dim=1)" not in text:
        raise SystemExit("ERROR: chunked weight concatenation missing.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check InstantMesh compat patches without a GPU.")
    parser.add_argument("--repo", default="", help="Existing InstantMesh checkout (default: fetch the pinned revision).")
    parser.add_argument("--keep", action="store_true", help="Keep the fetched files for inspection.")
    args = parser.parse_args(argv)

    bench = load_bench()
    print(f"Pinned upstream: {bench.INSTANTMESH_URL} @ {bench.INSTANTMESH_COMMIT}", flush=True)

    with tempfile.TemporaryDirectory(prefix="im_patchcheck_") as tmp:
        repo = Path(args.repo).expanduser().resolve() if args.repo else Path(tmp)
        if args.repo:
            missing = [rel for rel in FILES if not (repo / rel).is_file()]
            if missing:
                raise SystemExit(f"ERROR: {repo} is missing: {', '.join(missing)}")
            print(f"Using local checkout: {repo}", flush=True)
        else:
            fetch_tree(bench, repo)

        first = bench.patch_instantmesh_compat(repo)
        if sorted(first) != sorted(EXPECTED_PATCHES):
            missing = [p for p in EXPECTED_PATCHES if p not in first]
            extra = [p for p in first if p not in EXPECTED_PATCHES]
            raise SystemExit(
                "ERROR: unexpected patch set.\n"
                f"  missing: {missing or 'none'}\n  unexpected: {extra or 'none'}"
            )
        print(f"  pass 1 applied {len(first)} patches", flush=True)

        second = bench.patch_instantmesh_compat(repo)
        if second:
            raise SystemExit(f"ERROR: patches are not idempotent; pass 2 reported: {second}")
        print("  pass 2 applied 0 patches (idempotent)", flush=True)

        check_patch_text(bench, repo)
        print("  chunk patch text verified", flush=True)

        if args.keep:
            kept = Path.cwd() / "im_patchcheck_kept"
            import shutil

            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(repo, kept)
            print(f"  kept patched tree at {kept}", flush=True)

    numpy_equivalence_check()
    print("OK: InstantMesh compatibility patches are ready for a Colab/Kaggle run.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
