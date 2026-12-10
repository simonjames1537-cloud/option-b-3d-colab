#!/usr/bin/env python3
"""Colab/Kaggle-first single-image-to-3D pipeline using the official InstantMesh CLI.

Option B (multi-view / richer 3D): image -> Zero123++ multiview -> InstantMesh
reconstruction -> mesh/preview export. This wraps upstream `run.py` at a pinned
commit and records per-run artifacts for review.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
    "require_cuda": True,
}
REQUIRED_MODULES = (
    "omegaconf",
    "PIL",
    "einops",
    "transformers",
    "diffusers",
    "pytorch_lightning",
    "huggingface_hub",
    "rembg",
    "onnxruntime",
    "trimesh",
    "xatlas",
    "mcubes",  # pip package: PyMCubes
    "imageio",
)

# Pinned InstantMesh (08822c5) expects transformers 4.34.x APIs (e.g.
# find_pruneable_heads_and_indices in transformers.pytorch_utils).
TRANSFORMERS_COMPAT_SPEC = "transformers==4.34.1"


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
    for key in ("remove_background", "export_texmap", "save_video", "install_dependencies", "require_cuda"):
        config[key] = bool(config.get(key, DEFAULT_CONFIG[key]))

    if config["diffusion_steps"] < 1 or config["diffusion_steps"] > 200:
        raise ValueError("diffusion_steps must be between 1 and 200.")
    if config["view"] not in {4, 6}:
        raise ValueError("view must be 4 or 6.")
    if config["scale"] <= 0 or config["distance"] <= 0:
        raise ValueError("scale and distance must be greater than 0.")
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


def run_logged(command: list[str], log_path: Path, cwd: Path | None = None) -> int:
    print("[3D-B] " + " ".join(command), flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command,
            cwd=str(cwd) if cwd else None,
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
    """Apply small compatibility patches to the pinned upstream InstantMesh.

    - Newer diffusers/HF stacks require trust_remote_code=True for Zero123++ custom pipeline.
    - transformers>=5 removed pytorch_utils pruning helpers used by InstantMesh vendored
      DINO ViT; head pruning is unused during inference, so provide a safe fallback
      instead of downgrading transformers (which breaks diffusers/huggingface_hub).

    Patches are idempotent and only touch known locations.
    """
    applied: list[str] = []

    run_py = repo_path / "run.py"
    text = run_py.read_text(encoding="utf-8")
    if 'custom_pipeline="zero123plus"' in text and "trust_remote_code=True" not in text.split('custom_pipeline="zero123plus"', 1)[1].split(")", 1)[0]:
        old_call = """pipeline = DiffusionPipeline.from_pretrained(
    "sudo-ai/zero123plus-v1.2", 
    custom_pipeline="zero123plus",
    torch_dtype=torch.float16,
)"""
        new_call = """pipeline = DiffusionPipeline.from_pretrained(
    "sudo-ai/zero123plus-v1.2",
    custom_pipeline="zero123plus",
    torch_dtype=torch.float16,
    trust_remote_code=True,
)"""
        if old_call in text:
            text = text.replace(old_call, new_call)
            applied.append("trust_remote_code=True for Zero123++ pipeline")
        else:
            marker = 'custom_pipeline="zero123plus",'
            idx = text.find(marker)
            if idx != -1:
                window = text[idx:idx + 400]
                if "torch_dtype=torch.float16," in window and "trust_remote_code=True" not in window:
                    text = text.replace("torch_dtype=torch.float16,", "torch_dtype=torch.float16,\n        trust_remote_code=True,", 1)
                    applied.append("trust_remote_code=True for Zero123++ pipeline (fallback)")
    if "trust_remote_code=True for Zero123++ pipeline" in " ".join(applied) or ("custom_pipeline=\"zero123plus\"" in text and "trust_remote_code=True" in text.split('custom_pipeline="zero123plus"', 1)[1].split(")", 1)[0]):
        run_py.write_text(text, encoding="utf-8")

    dino_py = repo_path / "src" / "models" / "encoder" / "dino.py"
    if dino_py.is_file():
        dino = dino_py.read_text(encoding="utf-8")
        target = "from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer"
        replacement = """try:
    from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer
except ImportError:
    # transformers>=5 removed these helpers; InstantMesh only uses them for optional head pruning.
    def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
        raise RuntimeError("Head pruning unavailable with this transformers version")

    def prune_linear_layer(layer, index, dim=0):
        raise RuntimeError("Head pruning unavailable with this transformers version")"""
        if target in dino and "Head pruning unavailable with this transformers version" not in dino:
            dino_py.write_text(dino.replace(target, replacement), encoding="utf-8")
            applied.append("transformers pruning-helper compat for dino.py")
    return applied


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def _runtime_compat_repairs() -> list[str]:
    """Detect known-broken package combos (e.g. leftover from a bad downgrade).

    Runs in a subprocess so post-install checks see on-disk package state rather
    than stale modules cached in this process.
    """
    code = r"""
import importlib.util, json
repairs = []
# The earlier bad run downgraded huggingface_hub to 0.17.3, which breaks
# diffusers 0.43.0 (ImportError: cannot import name 'HF_HOME' ...).
if importlib.util.find_spec('diffusers') is not None:
    try:
        from huggingface_hub.constants import HF_HOME  # noqa: F401
    except Exception:
        repairs.append('huggingface_hub>=1.32.0,<3.0')
try:
    from importlib.metadata import version
except Exception:
    version = lambda name: None
try:
    tv = version('transformers')
except Exception:
    tv = None
if tv and str(tv).startswith('4.34.'):
    repairs.append('transformers>=4.41.0,<6.0')
try:
    tokv = version('tokenizers')
except Exception:
    tokv = None
if tokv and str(tokv).startswith('0.14.'):
    repairs.append('tokenizers>=0.19,<1.0')
seen=set(); out=[]
for r in repairs:
    k=r.lower()
    if k in seen: continue
    seen.add(k); out.append(r)
print(json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        return []
    try:
        data = json.loads((proc.stdout or "").strip() or "[]")
        return [str(x) for x in data] if isinstance(data, list) else []
    except Exception:
        return []


def install_dependencies(log_path: Path) -> None:
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    nvdiffrast_missing = importlib.util.find_spec("nvdiffrast") is None
    repairs = _runtime_compat_repairs()
    if not missing and not nvdiffrast_missing and not repairs:
        print("[3D-B] InstantMesh Python dependencies already available.", flush=True)
        return

    packages = []
    module_to_package = {
        "PIL": "Pillow",
        "pytorch_lightning": "pytorch-lightning",
        "huggingface_hub": "huggingface-hub",
        "onnxruntime": "onnxruntime",
        "mcubes": "PyMCubes",
    }
    for name in missing:
        if name == "rembg":
            packages.append("rembg[cpu]")
        else:
            packages.append(module_to_package.get(name, name))
    # Common runtime deps used by InstantMesh imports/configs.
    for extra in ("numpy", "torchvision", "tqdm", "scipy", "ninja"):
        if extra == "numpy":
            try:
                import numpy  # noqa: F401
                continue
            except Exception:
                packages.append("numpy")
                continue
        if importlib.util.find_spec(extra) is None:
            packages.append(extra)

    for r in repairs:
        print(f"[3D-B] Detected broken runtime package state; will install: {r}", flush=True)
        packages.append(r)

    # De-dup while preserving order.
    seen = set()
    deduped = []
    for pkg in packages:
        key = pkg.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(pkg)

    if deduped:
        print(f"[3D-B] Installing dependencies: {', '.join(deduped)}", flush=True)
        code = run_logged([sys.executable, "-m", "pip", "install", "-U", *deduped], log_path)
        if code:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            raise RuntimeError(f"Dependency installation failed with exit code {code}.\nLast installer output:\n{tail}")

    if importlib.util.find_spec("nvdiffrast") is None:
        print("[3D-B] Installing nvdiffrast from source against the active PyTorch environment.", flush=True)
        code = run_logged([sys.executable, "-m", "pip", "install", "--no-build-isolation", NVDIFFRAST_REQUIREMENT], log_path)
        if code:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            raise RuntimeError(f"nvdiffrast installation failed with exit code {code}.\nLast installer output:\n{tail}")

    still_missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if importlib.util.find_spec("nvdiffrast") is None:
        still_missing.append("nvdiffrast")
    repairs_after = _runtime_compat_repairs()
    if repairs_after:
        still_missing.append("runtime compat repairs still needed: " + ", ".join(repairs_after))
    if still_missing:
        raise RuntimeError("Dependency checks still failing after install: " + ", ".join(still_missing))

    # Log resolved versions (useful when Colab runtime packages drift).
    version_names = ["torch", "diffusers", "transformers", "huggingface_hub", "tokenizers", "xformers"]
    resolved = []
    for name in version_names:
        v = _pkg_version(name)
        if v:
            resolved.append(f"{name}={v}")
    if resolved:
        print("[3D-B] Resolved runtime package versions: " + ", ".join(resolved), flush=True)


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
            "scale": args.scale,
            "distance": args.distance,
            "export_texmap": args.export_texmap,
            "save_video": args.save_video,
            "remove_background": False if args.no_remove_bg else None,
            "install_dependencies": False if args.no_install_dependencies else None,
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
            config["resolved_model_config"] = str(model_config)
            result["model_config"] = str(model_config)

            if config["install_dependencies"]:
                install_dependencies(log_path)

            model_output_dir = work_dir / "instantmesh_output"
            model_output_dir.mkdir(parents=True, exist_ok=True)
            command = build_command(config, input_path, model_output_dir, repo_path, model_config)
            stage_started = time.perf_counter()
            return_code = run_logged(command, log_path, cwd=repo_path)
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
        write_json(result_path, result)
        meta = {
            "job_id": result.get("job_id"),
            "status": result.get("status"),
            "input_image": result.get("input_image"),
            "input_sha256": result.get("input_sha256"),
            "upstream": result["upstream"],
            "model_config": result.get("model_config"),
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
