#!/usr/bin/env python3
"""Colab/Kaggle-first single-image-to-3D pipeline using the official InstantMesh CLI.

Option B (multi-view / richer 3D): image -> Zero123++ multiview -> InstantMesh
reconstruction -> mesh/preview export. This wraps upstream `run.py` at a pinned
commit and records per-run artifacts for review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

INSTANTMESH_URL = "https://github.com/TencentARC/InstantMesh.git"
INSTANTMESH_COMMIT = "08822c52fdc399b93ea00e4fa9e596344ed52ccc"
NVDIFFRAST_REQUIREMENT = "git+https://github.com/NVlabs/nvdiffrast.git"
DEFAULT_CONFIG_NAME = "instant-mesh-large.yaml"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_CONFIG = {
    "job_id": "",
    "input_image": "",
    "instantmesh_repo": "",
    "model_config": DEFAULT_CONFIG_NAME,
    "diffusion_steps": 75,
    "seed": 42,
    "scale": 1.0,
    "distance": 4.5,
    "view": 6,
    "remove_background": True,
    "export_texmap": False,
    "save_video": False,
    "install_dependencies": True,
    "dependency_profile": "modern",
    "require_cuda": True,
    "grid_res": 0,  # 0 = keep the value from the InstantMesh YAML (128 upstream)
    # Cubes evaluated per FlexiCubes weight-MLP chunk. The upstream gather is one
    # 15 GiB temporary at grid_res=128; 131072 cubes bounds it at ~1 GiB.
    "flexicubes_chunk": 131072,
}
# Import name -> pip package, for modules whose names differ.
MODULE_TO_PACKAGE = {
    "PIL": "Pillow",
    "cv2": "opencv-python-headless",
    "pytorch_lightning": "pytorch-lightning",
    "huggingface_hub": "huggingface-hub",
    "mcubes": "PyMCubes",
    "rembg": "rembg[cpu]",
}

# Coherent package sets used when the runtime's diffusers/transformers/hub stack is
# broken. "modern" lets pip pick the newest mutually-compatible set (diffusers>=0.43
# needs huggingface_hub>=1.32, transformers 5.x needs hub>=2.4). "legacy" pins an older,
# mutually-compatible 4.x set that keeps the API InstantMesh's vendored DINO was written
# against (untested on Colab; use it if "modern" fails inside InstantMesh's own code).
DEPENDENCY_PROFILES = {
    "modern": ["diffusers", "transformers", "huggingface_hub", "tokenizers"],
    "legacy": ["diffusers==0.30.3", "transformers==4.44.2", "huggingface_hub==0.24.7", "tokenizers==0.19.1"],
}

# Run in a subprocess so it sees on-disk packages, not modules cached in this process.
# It imports exactly what InstantMesh's run.py will import (after compat patches).
IMPORT_SMOKE_TEST = r"""
import importlib, json, os, sys
repo = sys.argv[1]
os.chdir(repo)
sys.path.insert(0, repo)
targets = [
    "torch", "torchvision", "numpy", "PIL", "cv2", "einops", "omegaconf",
    "pytorch_lightning", "huggingface_hub", "tokenizers", "transformers", "diffusers",
    "rembg", "onnxruntime", "trimesh", "xatlas", "mcubes", "imageio", "nvdiffrast.torch",
    "zero123plus.pipeline", "src.models.encoder.dino", "src.models.lrm_mesh",
    "src.utils.mesh_util", "src.utils.infer_util",
]
failures = []
for target in targets:
    try:
        importlib.import_module(target)
    except Exception as exc:
        failures.append({
            "target": target,
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "missing_module": exc.name if isinstance(exc, ModuleNotFoundError) else None,
        })
print("SMOKE_JSON:" + json.dumps(failures))
"""

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def default_work_dir() -> Path:
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/option_b_3d_asset")
    return Path("outputs/3d_assets/option_b_3d_asset")


def load_config(config_path: str | None) -> dict:
    config = dict(DEFAULT_CONFIG)
    if config_path:
        path = Path(config_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Config file not found: {path}")
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded, dict):
            raise ValueError("Config file must contain a JSON object.")
        config.update(loaded)
        for key in ("input_image", "instantmesh_repo"):
            value = str(config.get(key) or "").strip()
            if value and not Path(value).is_absolute() and not (key == "input_image" and not value):
                config[key] = str((path.parent / value).resolve())

    config["model_config"] = str(config.get("model_config") or DEFAULT_CONFIG_NAME).strip()
    config["instantmesh_repo"] = str(config.get("instantmesh_repo") or "").strip()
    config["diffusion_steps"] = int(config.get("diffusion_steps", 75))
    config["seed"] = int(config.get("seed", 42))
    config["scale"] = float(config.get("scale", 1.0))
    config["distance"] = float(config.get("distance", 4.5))
    config["view"] = int(config.get("view", 6))
    config["grid_res"] = int(config.get("grid_res") or 0)
    config["flexicubes_chunk"] = int(config.get("flexicubes_chunk") or DEFAULT_CONFIG["flexicubes_chunk"])
    config["dependency_profile"] = str(config.get("dependency_profile") or "modern").strip().lower()
    if config["dependency_profile"] not in DEPENDENCY_PROFILES:
        raise ValueError(f"dependency_profile must be one of: {', '.join(DEPENDENCY_PROFILES)}.")
    for key in ("remove_background", "export_texmap", "save_video", "install_dependencies", "require_cuda"):
        config[key] = bool(config.get(key, DEFAULT_CONFIG[key]))

    if config["diffusion_steps"] < 1 or config["diffusion_steps"] > 200:
        raise ValueError("diffusion_steps must be between 1 and 200.")
    if config["view"] not in {4, 6}:
        raise ValueError("view must be 4 or 6.")
    if config["scale"] <= 0 or config["distance"] <= 0:
        raise ValueError("scale and distance must be greater than 0.")
    if config["grid_res"] and not 32 <= config["grid_res"] <= 128:
        raise ValueError("grid_res must be 0 (keep YAML value) or between 32 and 128.")
    if not 4096 <= config["flexicubes_chunk"] <= 1048576:
        raise ValueError("flexicubes_chunk must be between 4096 and 1048576 cubes.")
    if config.get("job_id"):
        config["job_id"] = str(config["job_id"]).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", config["job_id"]):
            raise ValueError("job_id must be 1-80 letters, numbers, dots, underscores, or hyphens.")
    return config


def discover_input_image(configured_path: str) -> Path:
    configured_path = str(configured_path or "").strip()
    if configured_path:
        candidate = Path(configured_path).expanduser().resolve()
        if not candidate.is_file():
            raise ValueError(f"Input image not found: {candidate}")
        if candidate.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported input image extension: {candidate.suffix}")
        return candidate

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates = sorted(
            path.resolve()
            for path in kaggle_input.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            sample = "\n".join(f"  - {path}" for path in candidates[:10])
            raise ValueError(
                f"Found {len(candidates)} images under /kaggle/input. Set input_image explicitly:\n" + sample
            )
    raise ValueError("No input image selected. Set input_image in the config or pass --input-image.")


def inspect_image(path: Path) -> dict:
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return {"format": image.format, "width": image.width, "height": image.height, "mode": image.mode}
    except Exception as exc:
        raise ValueError(f"Cannot read input image {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def subprocess_env() -> dict:
    """Environment for child processes: unbuffered logs and a discoverable CUDA toolkit
    (nvdiffrast JIT-compiles its CUDA plugin and needs nvcc + ninja)."""
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    # Reduce fragmentation OOM risk; must be set before CUDA allocator is initialized.
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cuda_home = env.get("CUDA_HOME") or env.get("CUDA_PATH")
    if not cuda_home:
        for candidate in ("/usr/local/cuda", "/usr/lib/cuda"):
            if (Path(candidate) / "bin" / "nvcc").is_file():
                cuda_home = candidate
                break
    if cuda_home:
        env.setdefault("CUDA_HOME", cuda_home)
        bin_dir = str(Path(cuda_home) / "bin")
        if bin_dir not in env.get("PATH", "").split(os.pathsep):
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    return env


def run_logged(command: list[str], log_path: Path, cwd: Path | None = None, extra_env: dict | None = None) -> int:
    print("[3D-B] " + " ".join(command), flush=True)
    env = subprocess_env()
    if extra_env:
        env.update(extra_env)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = process.wait()
        log.write(f"\n[exit_code] {return_code}\n")
    return return_code


def ensure_repo(repo_path: Path, log_path: Path) -> None:
    created = not repo_path.exists()
    if created:
        repo_path.parent.mkdir(parents=True, exist_ok=True)
        if run_logged(["git", "clone", "--no-checkout", INSTANTMESH_URL, str(repo_path)], log_path):
            raise RuntimeError("Could not clone the official InstantMesh repository; see run.log.")
    if not (repo_path / ".git").is_dir():
        raise RuntimeError(f"InstantMesh path exists but is not a Git checkout: {repo_path}")
    if created:
        if run_logged(["git", "-C", str(repo_path), "fetch", "--depth", "1", "origin", INSTANTMESH_COMMIT], log_path):
            raise RuntimeError("Could not fetch the pinned InstantMesh revision; see run.log.")
        if run_logged(["git", "-C", str(repo_path), "checkout", "--detach", INSTANTMESH_COMMIT], log_path):
            raise RuntimeError("Could not check out the pinned InstantMesh revision; see run.log.")
    else:
        current = subprocess.run(["git", "-C", str(repo_path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if current.returncode or current.stdout.strip() != INSTANTMESH_COMMIT:
            raise RuntimeError(
                f"Existing InstantMesh checkout is not the pinned revision {INSTANTMESH_COMMIT}. "
                "Choose a fresh instantmesh_repo path."
            )
    if not (repo_path / "run.py").is_file():
        raise RuntimeError(f"Pinned InstantMesh checkout is missing run.py: {repo_path}")


def patch_instantmesh_compat(repo_path: Path) -> list[str]:
    """Apply idempotent compatibility patches for current Transformers/Diffusers/PyTorch."""
    applied: list[str] = []

    run_py = repo_path / "run.py"
    if run_py.is_file():
        text = run_py.read_text(encoding="utf-8")
        original = text

        marker = 'custom_pipeline="zero123plus"'
        idx = text.find(marker)
        if idx != -1:
            close = text.find("\n)", idx)
            call_tail = text[idx:close] if close != -1 else text[idx:idx + 300]
            if "trust_remote_code" not in call_tail:
                if close != -1:
                    text = text[:close].rstrip() + "\n    trust_remote_code=True," + text[close:]
                else:
                    text = text.replace(marker + ",", marker + ", trust_remote_code=True,", 1)
                applied.append("trust_remote_code=True for Zero123++ pipeline")

        old_load = "torch.load(model_ckpt_path, map_location='cpu')"
        if old_load in text:
            text = text.replace(
                old_load,
                "torch.load(model_ckpt_path, map_location='cpu', weights_only=False)",
            )
            applied.append("weights_only=False for the Lightning reconstruction checkpoint")

        old_del = "# delete pipeline to save memory\ndel pipeline"
        new_del = """# delete pipeline to save memory
del pipeline
try:
    del rembg_session
except NameError:
    pass
import gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()"""
        if old_del in text and "torch.cuda.empty_cache()" not in text.split("# delete pipeline to save memory", 1)[-1][:200]:
            text = text.replace(old_del, new_del)
            applied.append("free diffusion/rembg memory before reconstruction")

        if text != original:
            run_py.write_text(text, encoding="utf-8")

    dino_py = repo_path / "src" / "models" / "encoder" / "dino.py"
    if not dino_py.is_file():
        raise RuntimeError(f"InstantMesh DINO encoder file not found: {dino_py}")

    dino = dino_py.read_text(encoding="utf-8")
    original_dino = dino

    target = "from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer"
    replacement = """try:
    from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer
except ImportError:
    # Optional head pruning is not used during InstantMesh inference.
    def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
        raise RuntimeError("Head pruning is unavailable with this Transformers version")

    def prune_linear_layer(layer, index, dim=0):
        raise RuntimeError("Head pruning is unavailable with this Transformers version")"""
    if target in dino and "Head pruning is unavailable with this Transformers version" not in dino:
        dino = dino.replace(target, replacement)
        applied.append("Transformers pruning-helper compatibility")

    # Transformers 5 removed PreTrainedModel.get_head_mask. At inference the
    # InstantMesh call uses head_mask=None, for which the old helper returned
    # one None entry per transformer layer. Match that behavior exactly.
    mask_pattern = re.compile(
        r"^(?P<indent>[ \t]*)head_mask\s*=\s*self\.get_head_mask\(\s*head_mask\s*,\s*self\.config\.num_hidden_layers\s*\)\s*$",
        re.MULTILINE,
    )
    get_head_mask_guard = "if hasattr(self, 'get_head_mask'):"
    if get_head_mask_guard not in dino and mask_pattern.search(dino):
        def replace_mask(match):
            indent = match.group("indent")
            return (
                f"{indent}{get_head_mask_guard}\n"
                f"{indent}    head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)\n"
                f"{indent}elif head_mask is None:\n"
                f"{indent}    head_mask = [None] * self.config.num_hidden_layers\n"
                f"{indent}else:\n"
                f"{indent}    raise RuntimeError('Non-empty head_mask is unsupported by this InstantMesh compatibility patch')"
            )
        dino = mask_pattern.sub(replace_mask, dino, count=1)
        applied.append("get_head_mask fallback for Transformers 5")

    if "self.config.use_return_dict" in dino:
        dino = dino.replace("self.config.use_return_dict", "self.config.return_dict")
        applied.append("return_dict config property")

    has_get_head_mask_call = bool(re.search(r"^\s*head_mask\s*=\s*self\.get_head_mask\(", dino, re.MULTILINE))
    if has_get_head_mask_call and get_head_mask_guard not in dino:
        raise RuntimeError(
            "Could not patch the get_head_mask call in dino.py. The upstream source differs from the expected InstantMesh revision."
        )

    if dino != original_dino:
        dino_py.write_text(dino, encoding="utf-8")

    verified = dino_py.read_text(encoding="utf-8")
    has_get_head_mask_call = bool(re.search(r"^\s*head_mask\s*=\s*self\.get_head_mask\(", verified, re.MULTILINE))
    if has_get_head_mask_call and get_head_mask_guard not in verified:
        raise RuntimeError("DINO compatibility patch verification failed: get_head_mask call remains.")

    applied.extend(patch_instantmesh_memory(repo_path))
    return applied


OPTB_CHUNK_MARKER = "[option-b] chunked FlexiCubes weight"
OPTB_STAGE_PREFIX = "[optb-stage]"

# Exact, chunked equivalent of the upstream block in OSGDecoder.get_geometry_prediction.
# The upstream code gathers (1, n_cubes*8, 3*triplane_dim) in one go: for grid_res=128 and
# triplane_dim=80 that is 16,777,216 x 240 x 4 B = 15.00 GiB. net_weight is a per-row MLP,
# so evaluating it chunk-by-chunk gives the same result with a bounded temporary.
_OPTB_CHUNK_TEMPLATE = (
    "{i}# " + OPTB_CHUNK_MARKER + " (set OPTION_B_FLEXICUBES_CHUNK to tune; default 131072 cubes)\n"
    "{i}import os as _optb_os\n"
    "{i}_optb_chunk = max(1, int(_optb_os.environ.get('OPTION_B_FLEXICUBES_CHUNK', '131072')))\n"
    "{i}_optb_weights = []\n"
    "{i}if flexicubes_indices.ndim == 3:\n"
    "{i}    _optb_cube_axis = 1\n"
    "{i}else:\n"
    "{i}    _optb_cube_axis = 0\n"
    "{i}for _optb_start in range(0, flexicubes_indices.shape[_optb_cube_axis], _optb_chunk):\n"
    "{i}    if flexicubes_indices.ndim == 3:\n"
    "{i}        _optb_idx = flexicubes_indices[:, _optb_start:_optb_start + _optb_chunk]\n"
    "{i}    else:\n"
    "{i}        _optb_idx = flexicubes_indices[_optb_start:_optb_start + _optb_chunk]\n"
    "{i}    _optb_cube_count = _optb_idx.shape[_optb_cube_axis]\n"
    "{i}    grid_features = torch.index_select(input=sampled_features, index=_optb_idx.reshape(-1), dim=1)\n"
    "{i}    grid_features = grid_features.reshape(\n"
    "{i}        sampled_features.shape[0], _optb_cube_count,\n"
    "{i}        _optb_idx.shape[-1] * sampled_features.shape[-1])\n"
    "{i}    _optb_weights.append(self.net_weight(grid_features) * 0.1)\n"
    "{i}    del grid_features\n"
    "{i}weight = torch.cat(_optb_weights, dim=1)\n"
    "{i}del _optb_weights"
)
_OPTB_CHUNK_TARGET = re.compile(
    r"^(?P<indent>[ \t]*)grid_features\s*=\s*torch\.index_select\(.*?\n"
    r"(?P=indent)weight\s*=\s*self\.net_weight\(grid_features\)\s*\*\s*0\.1[ \t]*$",
    re.MULTILINE | re.DOTALL,
)

_OPTB_LOG_HELPER = """
# [option-b] stage logging helper
import time as _optb_time
_optb_t0 = _optb_time.perf_counter()
def _optb_log(stage):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        print(f"[optb-stage] name={stage} t={_optb_time.perf_counter() - _optb_t0:.1f}s "
              f"alloc_gib={torch.cuda.memory_allocated() / 2**30:.2f} "
              f"stage_peak_gib={torch.cuda.max_memory_allocated() / 2**30:.2f} "
              f"reserved_gib={torch.cuda.memory_reserved() / 2**30:.2f}", flush=True)
        torch.cuda.reset_peak_memory_stats()
"""


def patch_instantmesh_memory(repo_path: Path) -> list[str]:
    """Idempotent VRAM patches: chunk the FlexiCubes weight MLP and add per-stage VRAM logging."""
    applied: list[str] = []

    synth = repo_path / "src" / "models" / "renderer" / "synthesizer_mesh.py"
    if not synth.is_file():
        raise RuntimeError(f"InstantMesh synthesizer not found: {synth}")
    text = synth.read_text(encoding="utf-8")
    if OPTB_CHUNK_MARKER not in text:
        match = _OPTB_CHUNK_TARGET.search(text)
        if not match:
            raise RuntimeError(
                "Could not patch the FlexiCubes index_select in synthesizer_mesh.py. "
                "The upstream source differs from the expected InstantMesh revision."
            )
        replacement = _OPTB_CHUNK_TEMPLATE.format(i=match.group("indent"))
        text = text[:match.start()] + replacement + text[match.end():]
        synth.write_text(text, encoding="utf-8")
        applied.append("chunked FlexiCubes weight MLP (bounds the 15 GiB index_select)")
    if OPTB_CHUNK_MARKER not in synth.read_text(encoding="utf-8"):
        raise RuntimeError("FlexiCubes chunk patch verification failed.")

    run_py = repo_path / "run.py"
    if run_py.is_file():
        text = run_py.read_text(encoding="utf-8")
        if "_optb_log" not in text:
            original = text
            helper_anchor = "from src.utils.infer_util import remove_background, resize_foreground, save_video\n"
            hooks = [
                ("model = model.eval()\n", "_optb_log('models_loaded')\n", ""),
                ("input_cameras = get_zero123plus_input_cameras(", None, None),
                ("        planes = model.forward_planes(images, input_cameras)\n", "        _optb_log('planes_done')\n", ""),
                ("        print(f\"Mesh saved to {mesh_path_idx}\")\n", "        _optb_log('mesh_saved')\n", ""),
            ]
            if helper_anchor in text and all(h[0] in text for h in hooks):
                text = text.replace(helper_anchor, helper_anchor + _OPTB_LOG_HELPER, 1)
                text = text.replace(hooks[0][0], hooks[0][0] + hooks[0][1], 1)
                text = text.replace(hooks[1][0], "_optb_log('multiview_done')\n" + hooks[1][0], 1)
                text = text.replace(hooks[2][0], hooks[2][0] + hooks[2][1], 1)
                text = text.replace(hooks[3][0], hooks[3][0] + hooks[3][1], 1)
                if text != original:
                    run_py.write_text(text, encoding="utf-8")
                    applied.append("per-stage VRAM/timing log lines in run.py")
    return applied


def write_grid_res_override(model_config: Path, grid_res: int, work_dir: Path) -> Path:
    """Copy the YAML with a different grid_res. The file name must stay identical: run.py derives
    the checkpoint name and the output folder from the YAML basename."""
    text = model_config.read_text(encoding="utf-8")
    new_text, count = re.subn(r"^(\s*grid_res:\s*)\d+", rf"\g<1>{grid_res}", text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"grid_res not found in {model_config}")
    out_dir = work_dir / "config_override"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / model_config.name
    out.write_text(new_text, encoding="utf-8")
    return out


def parse_stage_log(log_path: Path) -> list[dict]:
    stages: list[dict] = []
    if not log_path.is_file():
        return stages
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(OPTB_STAGE_PREFIX):
            continue
        record: dict = {}
        for token in line[len(OPTB_STAGE_PREFIX):].split():
            key, _, value = token.partition("=")
            record[key] = value if key == "name" else float(value.rstrip("s"))
        stages.append(record)
    return stages


def package_versions() -> dict:
    from importlib.metadata import version

    versions = {}
    for name in ("torch", "torchvision", "diffusers", "transformers", "huggingface_hub", "tokenizers", "xformers", "numpy"):
        try:
            versions[name] = version(name)
        except Exception:
            pass
    return versions


def import_smoke_test(repo_path: Path) -> list[dict]:
    """Import everything run.py needs in a fresh interpreter; return the failures."""
    proc = subprocess.run(
        [sys.executable, "-c", IMPORT_SMOKE_TEST, str(repo_path)],
        capture_output=True, text=True, env=subprocess_env(),
    )
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("SMOKE_JSON:"):
            return json.loads(line[len("SMOKE_JSON:"):])
    raise RuntimeError(
        f"Import smoke test crashed (exit {proc.returncode}).\n{(proc.stderr or proc.stdout or '')[-2000:]}"
    )


def _format_failures(failures: list[dict]) -> str:
    return "\n".join(f"  - {f['target']}: {f['error']}" for f in failures)


def install_dependencies(log_path: Path, repo_path: Path, profile: str = "modern") -> dict:
    """Install only what is actually broken/missing, verified by real imports.

    Returns the resolved package versions.
    """
    failures = import_smoke_test(repo_path)
    if not failures:
        print("[3D-B] InstantMesh Python dependencies already available.", flush=True)
        return package_versions()

    print("[3D-B] Import check found problems:\n" + _format_failures(failures), flush=True)
    packages: list[str] = []
    need_nvdiffrast = False
    needs_stack_repair = False
    for failure in failures:
        module = failure.get("missing_module")
        root = module.split(".")[0] if module else None
        if root == "torch":
            raise RuntimeError("PyTorch is missing. Use a CUDA-enabled runtime with PyTorch installed.")
        if root == "nvdiffrast":
            need_nvdiffrast = True
        elif root and root not in ("src", "zero123plus"):
            packages.append(MODULE_TO_PACKAGE.get(root, root))
        else:
            # Import-time error inside a package or the repo (API drift, bad hub version, ...).
            needs_stack_repair = True

    if needs_stack_repair:
        print(f"[3D-B] Repairing diffusers/transformers/hub stack (profile={profile}).", flush=True)
        packages.extend(DEPENDENCY_PROFILES[profile])
    if shutil.which("ninja", path=subprocess_env().get("PATH")) is None:
        packages.append("ninja")

    packages = list(dict.fromkeys(packages))
    if packages:
        print(f"[3D-B] Installing: {', '.join(packages)}", flush=True)
        code = run_logged([sys.executable, "-m", "pip", "install", "-U", *packages], log_path)
        if code:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            raise RuntimeError(f"Dependency installation failed with exit code {code}.\nLast installer output:\n{tail}")

    if need_nvdiffrast:
        if shutil.which("nvcc", path=subprocess_env().get("PATH")) is None:
            print("[3D-B] WARNING: nvcc not found; nvdiffrast compiles its CUDA plugin at first use and may fail.", flush=True)
        print("[3D-B] Installing nvdiffrast from source against the active PyTorch environment.", flush=True)
        code = run_logged([sys.executable, "-m", "pip", "install", "--no-build-isolation", NVDIFFRAST_REQUIREMENT], log_path)
        if code:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            raise RuntimeError(f"nvdiffrast installation failed with exit code {code}.\nLast installer output:\n{tail}")

    remaining = import_smoke_test(repo_path)
    if remaining:
        raise RuntimeError(
            "Imports still failing after install:\n" + _format_failures(remaining)
            + "\nTry Runtime -> Disconnect and delete runtime, or set dependency_profile to 'legacy' "
            "(--dependency-profile legacy)."
        )
    versions = package_versions()
    print("[3D-B] Resolved runtime package versions: " + ", ".join(f"{k}={v}" for k, v in versions.items()), flush=True)
    return versions


def torch_info() -> dict:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing. Use a CUDA-enabled runtime with PyTorch installed.") from exc
    info = {
        "torch": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",
    }
    if torch.cuda.is_available():
        info.update(
            device="cuda:0",
            gpu_name=torch.cuda.get_device_name(0),
            gpu_count=torch.cuda.device_count(),
            vram_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        )
    return info


def start_telemetry(path: Path):
    module_dir = Path(__file__).resolve().parent
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    try:
        import kaggle_telemetry
    except ImportError as exc:
        print(f"[3D-B] Telemetry helper unavailable; continuing without it: {exc}", flush=True)
        return None
    return kaggle_telemetry.start_telemetry(interval=2, out_path=str(path), to_stdout=True)


def sampled_peak_vram(telemetry_path: Path) -> float | None:
    peak = None
    if not telemetry_path.is_file():
        return peak
    for line in telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for gpu in record.get("gpus", []):
            used = gpu.get("mem_used_mb")
            if isinstance(used, (int, float)):
                peak = max(peak or 0, float(used))
    return peak


def resolve_model_config(repo_path: Path, configured: str) -> Path:
    raw = Path(configured)
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append((repo_path / raw).resolve())
        candidates.append((repo_path / "configs" / raw.name).resolve())
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(
        f"InstantMesh config not found: {configured}. "
        f"Tried: {', '.join(str(c) for c in candidates)}"
    )


def build_command(config: dict, input_path: Path, output_dir: Path, repo_path: Path, model_config: Path) -> list[str]:
    command = [
        sys.executable,
        str(repo_path / "run.py"),
        str(model_config),
        str(input_path),
        "--output_path",
        str(output_dir),
        "--diffusion_steps",
        str(config["diffusion_steps"]),
        "--seed",
        str(config["seed"]),
        "--scale",
        str(config["scale"]),
        "--distance",
        str(config["distance"]),
        "--view",
        str(config["view"]),
    ]
    if not config["remove_background"]:
        command.append("--no_rembg")
    if config["export_texmap"]:
        command.append("--export_texmap")
    if config["save_video"]:
        command.append("--save_video")
    return command


def collect_outputs(output_dir: Path, config_name: str, input_stem: str) -> dict:
    base = output_dir / config_name
    outputs = {}
    image = base / "images" / f"{input_stem}.png"
    if image.is_file():
        outputs["multiview_image"] = {"path": str(image), "size_bytes": image.stat().st_size}
    mesh_obj = base / "meshes" / f"{input_stem}.obj"
    if mesh_obj.is_file():
        outputs["mesh_obj"] = {"path": str(mesh_obj), "size_bytes": mesh_obj.stat().st_size}
    mesh_mtl = base / "meshes" / f"{input_stem}.mtl"
    if mesh_mtl.is_file():
        outputs["mesh_mtl"] = {"path": str(mesh_mtl), "size_bytes": mesh_mtl.stat().st_size}
    mesh_texture = base / "meshes" / f"{input_stem}.png"
    if mesh_texture.is_file():
        outputs["mesh_texture"] = {"path": str(mesh_texture), "size_bytes": mesh_texture.stat().st_size}
    video = base / "videos" / f"{input_stem}.mp4"
    if video.is_file():
        outputs["turntable"] = {"path": str(video), "size_bytes": video.stat().st_size}
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Option B 3D multiview asset pipeline (InstantMesh)")
    parser.add_argument("--config", default="", help="Optional JSON config file.")
    parser.add_argument("--input-image", default=None, help="Input image path.")
    parser.add_argument("--work", default="", help="Output directory root.")
    parser.add_argument("--instantmesh-repo", default="", help="InstantMesh checkout directory.")
    parser.add_argument("--model-config", default=None, help="InstantMesh YAML config (e.g. configs/instant-mesh-large.yaml).")
    parser.add_argument("--diffusion-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--view", type=int, choices=(4, 6), default=None)
    parser.add_argument("--grid-res", type=int, default=None,
                        help="Override FlexiCubes grid_res from the YAML (upstream 128; lower = coarser mesh, less VRAM).")
    parser.add_argument("--flexicubes-chunk", type=int, default=None,
                        help="Cubes per FlexiCubes weight-MLP chunk (default 131072; lower = less VRAM).")
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--export-texmap", action="store_true", default=None)
    parser.add_argument("--no-export-texmap", action="store_false", dest="export_texmap", default=None)
    parser.add_argument("--save-video", action="store_true", default=None)
    parser.add_argument("--no-save-video", action="store_false", dest="save_video", default=None)
    parser.add_argument("--no-remove-bg", action="store_true", default=None)
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU run (very slow; not recommended).")
    parser.add_argument("--validate-only", action="store_true", help="Validate config/input without cloning or running the model.")
    parser.add_argument("--no-install-dependencies", action="store_true")
    parser.add_argument("--dependency-profile", choices=sorted(DEPENDENCY_PROFILES), default=None,
                        help="Package set used to repair the diffusers/transformers stack (default: modern).")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    work_root = Path(args.work).expanduser().resolve() if args.work else default_work_dir().resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    work_dir = work_root
    log_path = work_dir / "run.log"
    result_path = work_dir / "results.json"
    telemetry_path = work_dir / "telemetry.jsonl"

    result = {
        "test": "option-b-3d-asset",
        "pipeline": "single-image -> Zero123++ multiview -> InstantMesh reconstruction -> mesh/preview",
        "status": "running",
        "started_at": now_iso(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "upstream": {"repository": INSTANTMESH_URL, "commit": INSTANTMESH_COMMIT},
    }
    telemetry = None
    try:
        config_path = args.config or (str(Path(__file__).resolve().parent / "job_config.json")
                                      if (Path(__file__).resolve().parent / "job_config.json").is_file()
                                      else "")
        config = load_config(config_path or None)
        overrides = {
            "input_image": args.input_image,
            "instantmesh_repo": args.instantmesh_repo or None,
            "model_config": args.model_config,
            "diffusion_steps": args.diffusion_steps,
            "seed": args.seed,
            "view": args.view,
            "grid_res": args.grid_res,
            "flexicubes_chunk": args.flexicubes_chunk,
            "scale": args.scale,
            "distance": args.distance,
            "export_texmap": args.export_texmap,
            "save_video": args.save_video,
            "remove_background": False if args.no_remove_bg else None,
            "install_dependencies": False if args.no_install_dependencies else None,
            "dependency_profile": args.dependency_profile,
            "require_cuda": False if args.allow_cpu else None,
        }
        config.update({key: value for key, value in overrides.items() if value is not None})
        input_path = discover_input_image(str(config.get("input_image") or ""))
        image_info = inspect_image(input_path)

        config["job_id"] = str(config.get("job_id") or datetime.now().strftime("3d-b-%Y%m%d-%H%M%S-%f"))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", config["job_id"]):
            raise ValueError("job_id must be 1-80 letters, numbers, dots, underscores, or hyphens.")
        run_dir = work_root / config["job_id"]
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"Output already exists for job_id {config['job_id']!r}; use a unique job_id.") from exc
        work_dir = run_dir
        log_path = work_dir / "run.log"
        result_path = work_dir / "results.json"
        telemetry_path = work_dir / "telemetry.jsonl"
        input_copy = work_dir / f"input{input_path.suffix.lower()}"
        shutil.copy2(input_path, input_copy)
        config["resolved_input_image"] = str(input_path)
        config["input_image_copy"] = str(input_copy)
        config["input_sha256"] = sha256_file(input_path)
        config["input_image_info"] = image_info
        config["work_dir"] = str(work_dir)

        result.update(
            job_id=config["job_id"],
            config=config,
            input_image=str(input_path),
            input_image_copy=str(input_copy),
            input_sha256=config["input_sha256"],
            input_image_info=image_info,
        )
        write_json(result_path, result)

        if args.validate_only:
            result.update(status="ready", message="Configuration and input image are valid; inference was not run.")
            return_code = 0
        else:
            result["torch_info"] = torch_info()
            if config["require_cuda"] and not result["torch_info"]["cuda_available"]:
                raise RuntimeError("CUDA GPU is unavailable. Enable a CUDA GPU runtime, or pass --allow-cpu for a slow CPU run.")
            telemetry = start_telemetry(telemetry_path)

            repo_path = Path(config["instantmesh_repo"] or work_root / "InstantMesh").expanduser().resolve()
            result["instantmesh_repo"] = str(repo_path)
            ensure_repo(repo_path, log_path)
            patches = patch_instantmesh_compat(repo_path)
            if patches:
                print("[3D-B] Applied upstream compatibility patches: " + "; ".join(patches), flush=True)
            config["resolved_instantmesh_repo"] = str(repo_path)
            config["compat_patches"] = patches
            model_config = resolve_model_config(repo_path, config["model_config"])
            if config["grid_res"]:
                model_config = write_grid_res_override(model_config, config["grid_res"], work_dir)
            config["resolved_model_config"] = str(model_config)
            result["model_config"] = str(model_config)

            if config["install_dependencies"]:
                result["package_versions"] = install_dependencies(log_path, repo_path, config["dependency_profile"])
            else:
                result["package_versions"] = package_versions()

            # Reapply and verify compatibility after dependency installation and
            # immediately before inference.
            post_install_patches = patch_instantmesh_compat(repo_path)
            if post_install_patches:
                print(
                    "[3D-B] Applied post-install compatibility patches: "
                    + "; ".join(post_install_patches),
                    flush=True,
                )
            config["compat_patches"] = list(dict.fromkeys(
                config.get("compat_patches", []) + post_install_patches
            ))

            model_output_dir = work_dir / "instantmesh_output"
            model_output_dir.mkdir(parents=True, exist_ok=True)
            command = build_command(config, input_path, model_output_dir, repo_path, model_config)
            # Consumed by the patched FlexiCubes decoder; keeps the largest single
            # allocation proportional to the chunk size instead of the full grid.
            inference_env = {"OPTION_B_FLEXICUBES_CHUNK": str(config["flexicubes_chunk"])}
            print(
                f"[3D-B] FlexiCubes chunk = {config['flexicubes_chunk']} cubes "
                f"(grid_res={config['grid_res'] or 'yaml'})",
                flush=True,
            )
            stage_started = time.perf_counter()
            return_code = run_logged(command, log_path, cwd=repo_path, extra_env=inference_env)
            generation_seconds = round(time.perf_counter() - stage_started, 3)
            if return_code:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"InstantMesh exited with code {return_code}. Last log output:\n{tail}")

            outputs = collect_outputs(model_output_dir, model_config.stem, input_path.stem)
            if "mesh_obj" not in outputs:
                raise RuntimeError("InstantMesh exited successfully but no mesh OBJ was found in the output directory.")

            result.update(
                status="ok",
                outputs=outputs,
                generation_seconds=generation_seconds,
                total_time_s=round(time.perf_counter() - started, 3),
                sampled_peak_gpu_memory_mb=sampled_peak_vram(telemetry_path),
            )
            result["gpu_memory_note"] = (
                "Peak GPU memory is sampled from nvidia-smi every 2 seconds and may miss brief peaks."
                if result["sampled_peak_gpu_memory_mb"] is not None
                else "No GPU memory samples were recorded."
            )
            return_code = 0
    except Exception as exc:
        result.update(status="error", error=str(exc), traceback=traceback.format_exc()[-5000:])
        print(f"[3D-B] ERROR: {exc}", file=sys.stderr, flush=True)
        return_code = 1
    finally:
        if telemetry is not None:
            telemetry.stop()
        result["finished_at"] = now_iso()
        result["total_time_s"] = round(time.perf_counter() - started, 3)
        result["run_log_file"] = str(log_path) if log_path.is_file() else None
        result["telemetry_file"] = str(telemetry_path) if telemetry_path.is_file() else None
        result["stage_log"] = parse_stage_log(log_path)
        write_json(result_path, result)
        meta = {
            "job_id": result.get("job_id"),
            "status": result.get("status"),
            "input_image": result.get("input_image"),
            "input_sha256": result.get("input_sha256"),
            "upstream": result["upstream"],
            "model_config": result.get("model_config"),
            "flexicubes_chunk": (result.get("config") or {}).get("flexicubes_chunk"),
            "grid_res": (result.get("config") or {}).get("grid_res"),
            "config": result.get("config"),
            "outputs": result.get("outputs", {}),
            "timings_s": {"generation_seconds": result.get("generation_seconds"), "total_time_s": result.get("total_time_s")},
            "torch_info": result.get("torch_info"),
            "run_log_file": result.get("run_log_file"),
        }
        write_json(work_dir / "meta.json", meta)
        print(f"[3D-B] status={result['status']} | results={result_path}", flush=True)
        print(f"[3D-B] metadata={work_dir / 'meta.json'}", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
