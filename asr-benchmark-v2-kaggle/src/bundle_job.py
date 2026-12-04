"""Single-file job bundler and Kaggle CLI execution helpers.

`kaggle kernels push` for `kernel_type: "script"` uploads ONLY the single `code_file`.
This bundler embeds all required `src/` modules, `config.json`, and small metadata files
into `jobs/<job_name>/run_job.py` with SHA-256 verification so remote execution has zero
missing-module or missing-file surprises.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

KAGGLE_BIN = "/Users/bo/.local/bin/kaggle"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundled_job(
    project_root: Path,
    entry_script: Path,
    out_job_dir: Path,
    kernel_metadata: Dict[str, Any],
    include_rel_paths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Bundle entry_script and project files into out_job_dir/run_job.py + kernel-metadata.json."""
    project_root = project_root.resolve()
    entry_script = entry_script.resolve()
    out_job_dir = out_job_dir.resolve()
    out_job_dir.mkdir(parents=True, exist_ok=True)

    meta = dict(kernel_metadata)
    meta["language"] = "python"
    meta["kernel_type"] = "script"
    meta["code_file"] = "run_job.py"
    meta["is_private"] = True

    rel_paths = list(include_rel_paths or [])
    entry_rel = str(entry_script.relative_to(project_root))
    if entry_rel not in rel_paths:
        rel_paths.append(entry_rel)

    embedded: Dict[str, Dict[str, str]] = {}
    tree_hasher = hashlib.sha256()

    for rel in sorted(set(rel_paths)):
        fpath = project_root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Bundled file missing: {fpath}")
        raw = fpath.read_bytes()
        f_sha = _sha256_bytes(raw)
        b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
        embedded[rel] = {"sha256": f_sha, "z_b64": b64}
        tree_hasher.update(rel.encode("utf-8"))
        tree_hasher.update(b"\0")
        tree_hasher.update(f_sha.encode("ascii"))
        tree_hasher.update(b"\n")

    bundle_sha256 = tree_hasher.hexdigest()
    is_gpu = bool(meta.get("enable_gpu", False))

    gpu_preamble = (
        'os.environ["CUDA_VISIBLE_DEVICES"] = "0"\n' if is_gpu else ""
    )

    embedded_json = json.dumps(embedded, sort_keys=True, separators=(",", ":"))
    file_list_comment = "\n".join(
        f"#   - {rel}: {embedded[rel]['sha256']}" for rel in sorted(embedded)
    )

    script_text = f'''#!/usr/bin/env python3
# Auto-generated single-file Kaggle script bundle.
# Entry: {entry_rel}
# BUNDLE_TREE_SHA256: {bundle_sha256}
# Embedded files:
{file_list_comment}

import os
{gpu_preamble}import base64
import hashlib
import json
import runpy
import sys
import zlib
from pathlib import Path

BUNDLE_TREE_SHA256 = "{bundle_sha256}"
ENTRY_REL = "{entry_rel}"
_EMBEDDED_FILES = json.loads({embedded_json!r})


def _extract_bundle() -> Path:
    bundle_dir = Path("/tmp") / f"asr_v2_bundle_{{BUNDLE_TREE_SHA256[:12]}}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for rel, info in _EMBEDDED_FILES.items():
        raw = zlib.decompress(base64.b64decode(info["z_b64"]))
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != info["sha256"]:
            raise RuntimeError(f"Bundle SHA-256 mismatch for {{rel}}: {{actual_sha}} != {{info['sha256']}}")
        target = bundle_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return bundle_dir


def main() -> None:
    bundle_dir = _extract_bundle()
    os.environ["ASR_V2_BUNDLE_ROOT"] = str(bundle_dir)
    os.environ["ASR_V2_BUNDLE_SHA256"] = BUNDLE_TREE_SHA256
    if str(bundle_dir) not in sys.path:
        sys.path.insert(0, str(bundle_dir))
    os.chdir(bundle_dir)
    runpy.run_path(str(bundle_dir / ENTRY_REL), run_name="__main__")


if __name__ == "__main__":
    main()
'''

    run_job_path = out_job_dir / "run_job.py"
    run_job_path.write_text(script_text, encoding="utf-8")

    meta_path = out_job_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "job_dir": str(out_job_dir),
        "run_job_path": str(run_job_path),
        "metadata_path": str(meta_path),
        "bundle_sha256": bundle_sha256,
        "embedded_count": len(embedded),
        "size_bytes": run_job_path.stat().st_size,
    }


def kaggle_push(job_dir: Path, accelerator: Optional[str] = None) -> str:
    cmd = [KAGGLE_BIN, "kernels", "push", "-p", str(job_dir)]
    if accelerator:
        cmd.extend(["--accelerator", accelerator])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return (res.stdout + "\n" + res.stderr).strip()


def kaggle_status(kernel_id: str) -> str:
    res = subprocess.run(
        [KAGGLE_BIN, "kernels", "status", kernel_id],
        capture_output=True,
        text=True,
        check=True,
    )
    return (res.stdout + "\n" + res.stderr).strip()


def parse_kernel_status(status_text: str) -> str:
    m = re.search(r'has status\s+"?([A-Za-z0-9_.-]+)"?', status_text)
    if m:
        raw_token = m.group(1).strip()
        # Kaggle CLI 2.x prints enum names like "KernelWorkerStatus.COMPLETE" or "KernelWorkerStatus.ERROR"
        return raw_token.split(".")[-1].upper()
    upper = status_text.upper()
    for state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "RUNNING", "QUEUED"):
        if state in upper:
            return state
    return "UNKNOWN"


def kaggle_wait(
    kernel_id: str,
    poll_interval_s: int = 20,
    timeout_s: int = 14400,
    max_consecutive_errors: int = 10,
) -> str:
    t0 = time.monotonic()
    consec_errs = 0
    while True:
        try:
            raw = kaggle_status(kernel_id)
            consec_errs = 0
        except subprocess.CalledProcessError as exc:
            consec_errs += 1
            elapsed = int(time.monotonic() - t0)
            print(
                f"[{elapsed:4d}s] {kernel_id}: transient status error ({consec_errs}/{max_consecutive_errors}): "
                f"{exc.stderr or exc.stdout or exc}",
                flush=True,
            )
            if consec_errs >= max_consecutive_errors:
                raise
            time.sleep(poll_interval_s)
            continue
        st = parse_kernel_status(raw)
        elapsed = int(time.monotonic() - t0)
        print(f"[{elapsed:4d}s] {kernel_id}: {raw}", flush=True)
        if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
            return st
        if elapsed >= timeout_s:
            raise TimeoutError(f"Timed out waiting for {kernel_id} after {timeout_s}s (last={raw})")
        time.sleep(poll_interval_s)


def kaggle_output(
    kernel_id: str,
    dest_dir: Path,
    file_pattern: Optional[str] = None,
    force: bool = True,
) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [KAGGLE_BIN, "kernels", "output", kernel_id, "-p", str(dest_dir)]
    if force:
        cmd.append("-o")
    if file_pattern:
        cmd.extend(["--file-pattern", file_pattern])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return (res.stdout + "\n" + res.stderr).strip()
