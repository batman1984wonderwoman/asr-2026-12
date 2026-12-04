"""Kaggle /kaggle/input auto-discovery, SHA-256 verification, and offline wheel helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_pcm16_wav(path: Path) -> str:
    import soundfile as sf

    arr, sr = sf.read(str(path), dtype="int16")
    h = hashlib.sha256()
    h.update(f"{sr}:{arr.shape}".encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _iter_files_limited(root: Path, filename: str, max_depth: int = 5) -> Iterable[Path]:
    if not root.exists():
        return
    root_parts = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        if len(cur.parts) - root_parts > max_depth:
            dirnames[:] = []
            continue
        if filename in filenames:
            yield cur / filename


def find_benchmark_dir(input_root: Path = Path("/kaggle/input")) -> Path:
    """Locate mounted asr-build-benchmark-v2 directory containing manifest.jsonl and audio_hashes.json."""
    for candidate in sorted(_iter_files_limited(input_root, "manifest.jsonl", max_depth=5)):
        parent = candidate.parent
        if (parent / "audio_hashes.json").is_file() or (parent / "smoke_ids.json").is_file():
            return parent
    raise FileNotFoundError(f"Could not find benchmark manifest.jsonl under {input_root}")


def find_models_prepare_dir(input_root: Path = Path("/kaggle/input")) -> Path:
    """Locate mounted asr-prepare-models directory containing model_manifest.json."""
    for candidate in sorted(_iter_files_limited(input_root, "model_manifest.json", max_depth=5)):
        return candidate.parent
    raise FileNotFoundError(f"Could not find model_manifest.json under {input_root}")


def find_qwen_model_dir(
    input_root: Path = Path("/kaggle/input"),
    prepare_dir: Optional[Path] = None,
) -> Path:
    """Locate Qwen3-ASR-1.7B model directory (preferring Kaggle model_sources mount)."""
    candidates: List[Path] = []
    for cfg in sorted(_iter_files_limited(input_root, "config.json", max_depth=8)):
        p = cfg.parent
        if "qwen" in str(p).lower() and (
            (p / "model.safetensors.index.json").is_file() or (p / "model.safetensors").is_file()
        ):
            candidates.append(p)
    if candidates:
        # Prefer direct Kaggle model mount over prepare_dir fallback if both exist
        for c in candidates:
            if prepare_dir is None or prepare_dir not in c.parents:
                return c
        return candidates[0]
    if prepare_dir is not None:
        fallback = prepare_dir / "qwen3_asr_1_7b"
        if (fallback / "config.json").is_file():
            return fallback
    raise FileNotFoundError(f"Could not locate Qwen3-ASR-1.7B weights under {input_root}")


def verify_torch_unchanged(before_torch: str, before_ta: str) -> None:
    import torch
    import torchaudio

    assert torch.__version__ == before_torch, (
        f"Pre-installed torch was altered! before={before_torch}, after={torch.__version__}"
    )
    assert torchaudio.__version__ == before_ta, (
        f"Pre-installed torchaudio was altered! before={before_ta}, after={torchaudio.__version__}"
    )


def install_offline_wheels(wheels_dir: Path, extra_flags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Install pre-downloaded offline .whl packages without touching pre-installed torch/torchaudio/CUDA."""
    import torch
    import torchaudio

    before_torch = torch.__version__
    before_ta = torchaudio.__version__
    before_cuda = torch.version.cuda

    wheels = sorted(wheels_dir.glob("*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No .whl files found in {wheels_dir}")

    # Safety check: ensure no torch/nvidia/triton wheel slipped into offline wheels_dir
    forbidden_prefixes = ("torch-", "torchaudio-", "torchvision-", "triton-", "nvidia_")
    bad = [w.name for w in wheels if w.name.lower().startswith(forbidden_prefixes)]
    if bad:
        raise RuntimeError(f"Forbidden GPU/core wheels found in offline wheel dir: {bad}")

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--find-links",
        str(wheels_dir),
        "--no-deps",
        "--quiet",
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend(str(w) for w in wheels)
    subprocess.run(cmd, check=True)

    verify_torch_unchanged(before_torch, before_ta)
    return {
        "installed_wheel_count": len(wheels),
        "torch_version": before_torch,
        "torchaudio_version": before_ta,
        "cuda_version": before_cuda,
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
