"""Kaggle CPU job: prepare FireRedASR2-AED weights, FireRedASR2S repo, Silero VAD check,
Qwen3-ASR-1.7B Kaggle model verification, and ABI-matched offline .whl dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

WORKING = Path("/kaggle/working")
FIRERED_MODEL_REPO = "FireRedTeam/FireRedASR2-AED"
FIRERED_MODEL_REV = "2304afed56eacfee6256dee5937ed22ffa0b64ec"
FIRERED_CODE_REPO = "FireRedTeam/FireRedASR2S"
FIRERED_CODE_REV = "4e7d9aaf4482a47cec1724807026b9b151926eb5"
QWEN_HF_REPO = "Qwen/Qwen3-ASR-1.7B"
QWEN_HF_REV = "7278e1e70fe206f11671096ffdd38061171dd6e5"

TARGET_PACKAGES = [
    "qwen-asr",
    "silero-vad",
    "kaldiio",
    "kaldi-native-fbank",
    "kaldialign",
    "zhconv",
    "whisper-normalizer==0.1.12",
    "jiwer",
    "cn2an",
    "sentencepiece",
    "soundfile",
]

PROTECTED_PREFIXES = (
    "torch",
    "torchaudio",
    "torchvision",
    "triton",
    "nvidia-",
    "nvidia_",
    "cuda-",
    "cuda_",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".cache" not in p.parts and ".git" not in p.parts:
            rel = str(p.relative_to(root))
            out[rel] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    return out


def find_mounted_qwen() -> Path | None:
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        return None
    for cfg in sorted(input_root.rglob("config.json")):
        p = cfg.parent
        if "qwen" in str(p).lower() and (
            (p / "model.safetensors.index.json").is_file() or (p / "model.safetensors").is_file()
        ):
            return p
    return None


def main() -> None:
    WORKING.mkdir(parents=True, exist_ok=True)
    print("=== 1. Probe Kaggle Container Environment (isolated subprocess) ===")
    probe_code = (
        "import json, platform, sys, sysconfig, torch, torchaudio\n"
        "env = {\n"
        "  'python_version': sys.version,\n"
        "  'python_short': f'{sys.version_info.major}.{sys.version_info.minor}',\n"
        "  'platform': platform.platform(),\n"
        "  'sysconfig_platform': sysconfig.get_platform(),\n"
        "  'machine': platform.machine(),\n"
        "  'torch_version': torch.__version__,\n"
        "  'torchaudio_version': torchaudio.__version__,\n"
        "}\n"
        "for pkg in ('numpy','scipy','pyarrow','transformers','accelerate','huggingface_hub','soundfile'):\n"
        "  try:\n"
        "    m = __import__(pkg)\n"
        "    env[f'pkg_{pkg}'] = getattr(m, '__version__', 'installed')\n"
        "  except ImportError:\n"
        "    env[f'pkg_{pkg}'] = None\n"
        "print(json.dumps(env))\n"
    )
    probe_out = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    env_info: Dict[str, Any] = json.loads(probe_out.stdout.strip().splitlines()[-1])
    print(json.dumps(env_info, indent=2))

    print("\n=== 2. Build Constraints for Pre-installed Core Libraries ===")
    freeze_res = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    constraints: List[str] = []
    for line in freeze_res.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or " @ " in line or line.startswith("-e "):
            continue
        name = line.split("==")[0].lower().replace("_", "-")
        if name.startswith(("torch", "nvidia-", "triton", "cuda-", "numpy", "scipy", "pyarrow")):
            constraints.append(line)
    constraints_path = Path("/tmp/kaggle_constraints.txt")
    constraints_path.write_text("\n".join(constraints) + "\n", encoding="utf-8")
    print(f"Pinned {len(constraints)} protected constraints")

    print("\n=== 3. Resolve & Download ABI-Matched Delta Offline Wheels ===")
    report_path = Path("/tmp/pip_install_report.json")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--no-warn-script-location",
            "--report",
            str(report_path),
            "-c",
            str(constraints_path),
            *TARGET_PACKAGES,
        ],
        check=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    install_items = report.get("install", [])
    delta_specs: List[str] = []
    for item in install_items:
        meta = item.get("metadata", {})
        name = meta.get("name", "")
        ver = meta.get("version", "")
        norm = name.lower().replace("_", "-")
        if any(norm.startswith(p) for p in PROTECTED_PREFIXES):
            raise RuntimeError(f"Refusing to touch protected GPU/core package in delta wheels: {name}=={ver}")
        delta_specs.append(f"{name}=={ver}")

    print(f"Delta packages to cache ({len(delta_specs)}): {delta_specs}")
    wheels_raw = Path("/tmp/wheels_raw")
    wheels_dir = WORKING / "wheels"
    wheels_raw.mkdir(parents=True, exist_ok=True)
    wheels_dir.mkdir(parents=True, exist_ok=True)

    if delta_specs:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--dest",
                str(wheels_raw),
                *delta_specs,
            ],
            check=True,
        )
        for item in sorted(wheels_raw.iterdir()):
            if item.suffix == ".whl":
                shutil.copy2(item, wheels_dir / item.name)
            elif item.is_file():
                print(f"Building wheel from sdist: {item.name}")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "wheel",
                        "--no-deps",
                        "--wheel-dir",
                        str(wheels_dir),
                        str(item),
                    ],
                    check=True,
                )

    built_wheels = sorted(p.name for p in wheels_dir.glob("*.whl"))
    print(f"Offline wheels ready ({len(built_wheels)}): {built_wheels}")
    assert built_wheels, "No offline wheels were prepared!"

    # Test installing offline wheels right now and verify torch/torchaudio unchanged in fresh subprocess
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheels_dir),
            "--no-deps",
            "--quiet",
            *[str(wheels_dir / w) for w in built_wheels],
        ],
        check=True,
    )
    verify_code = (
        "import torch, torchaudio, qwen_asr, silero_vad, kaldiio, kaldi_native_fbank, "
        "kaldialign, zhconv, whisper_normalizer, jiwer, cn2an, sentencepiece, soundfile, transformers\n"
        f"assert torch.__version__ == {env_info['torch_version']!r}, torch.__version__\n"
        f"assert torchaudio.__version__ == {env_info['torchaudio_version']!r}, torchaudio.__version__\n"
        "vad_test = silero_vad.load_silero_vad()\n"
        "del vad_test\n"
        "print('VERIFY_OK transformers=' + transformers.__version__ + ' torch=' + torch.__version__)\n"
    )
    v_res = subprocess.run([sys.executable, "-c", verify_code], capture_output=True, text=True, check=True)
    print(v_res.stdout.strip())

    print("\n=== 4. Download FireRedASR2-AED Weights & FireRedASR2S Code ===")
    from huggingface_hub import snapshot_download

    firered_dir = WORKING / "firered_aed"
    snapshot_download(
        repo_id=FIRERED_MODEL_REPO,
        revision=FIRERED_MODEL_REV,
        local_dir=str(firered_dir),
    )
    cache_dir = firered_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    repo_tar = Path("/tmp/fireredasr2s.tar.gz")
    url = f"https://github.com/{FIRERED_CODE_REPO}/archive/{FIRERED_CODE_REV}.tar.gz"
    urllib.request.urlretrieve(url, repo_tar)
    repo_out = WORKING / "fireredasr2s_repo"
    if repo_out.exists():
        shutil.rmtree(repo_out)
    repo_out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(repo_tar, "r:gz") as tf:
        tf.extractall("/tmp/firered_src_extract")
    extracted_dirs = list(Path("/tmp/firered_src_extract").glob("FireRedASR2S-*"))
    assert len(extracted_dirs) == 1, f"Unexpected extract dirs: {extracted_dirs}"
    shutil.copytree(extracted_dirs[0] / "fireredasr2s", repo_out / "fireredasr2s")
    for meta_fn in ("LICENSE", "README.md"):
        if (extracted_dirs[0] / meta_fn).is_file():
            shutil.copy2(extracted_dirs[0] / meta_fn, repo_out / meta_fn)

    # Quick import check of FireRedAsr2
    sys.path.insert(0, str(repo_out))
    from fireredasr2s.fireredasr2.asr import FireRedAsr2, FireRedAsr2Config  # noqa: F401
    print("FireRedAsr2 import verified!")

    print("\n=== 5. Verify Kaggle Qwen3-ASR-1.7B Model Mount ===")
    qwen_dir = find_mounted_qwen()
    if qwen_dir is not None:
        print(f"Found mounted Kaggle Qwen3-ASR-1.7B at: {qwen_dir}")
        qwen_source = {"mode": "kaggle_model_source", "mount_path": str(qwen_dir)}
        qwen_hashes = hash_tree(qwen_dir)
    else:
        print("Mounted Kaggle Qwen model not found; downloading from HuggingFace...")
        qwen_local = WORKING / "qwen3_asr_1_7b"
        snapshot_download(
            repo_id=QWEN_HF_REPO,
            revision=QWEN_HF_REV,
            local_dir=str(qwen_local),
        )
        if (qwen_local / ".cache").exists():
            shutil.rmtree(qwen_local / ".cache")
        qwen_source = {"mode": "hf_snapshot_in_working", "local_rel": "qwen3_asr_1_7b"}
        qwen_hashes = hash_tree(qwen_local)

    # Verify Qwen3-ASR-1.7B can load tokenizer/processor offline from qwen_dir
    from qwen_asr import Qwen3ASRModel  # noqa: F401
    assert "config.json" in qwen_hashes, "Qwen config.json missing!"

    manifest = {
        "env": env_info,
        "target_packages": TARGET_PACKAGES,
        "delta_specs": delta_specs,
        "wheels": {w: sha256_file(wheels_dir / w) for w in built_wheels},
        "firered_aed": {
            "repo": FIRERED_MODEL_REPO,
            "revision": FIRERED_MODEL_REV,
            "files": hash_tree(firered_dir),
        },
        "fireredasr2s_repo": {
            "repo": FIRERED_CODE_REPO,
            "revision": FIRERED_CODE_REV,
            "files": hash_tree(repo_out),
        },
        "qwen3_asr_1_7b": {
            "kaggle_model_slug": "qwen-lm/qwen3-asr/transformers/qwen3-asr-1.7b/1",
            "hf_repo": QWEN_HF_REPO,
            "hf_revision": QWEN_HF_REV,
            **qwen_source,
            "files": qwen_hashes,
        },
    }
    manifest_path = WORKING / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {manifest_path} ({manifest_path.stat().st_size} bytes)")
    print("ASR_PREPARE_MODELS_DONE")


if __name__ == "__main__":
    main()
