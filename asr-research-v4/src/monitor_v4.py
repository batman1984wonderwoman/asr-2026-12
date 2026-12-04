"""Bulletproof Kaggle kernel monitor for v4 with automatic OAuth token refresh via `kaggle auth print-access-token`."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

STATE = re.compile(r'has status\s+"?(?:[\w]+\.)?([A-Z_]+)"?')
ACTIVE = {"QUEUED", "RUNNING"}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED", "DEADLINE_EXCEEDED"}


_CACHED_TOKEN: tuple[str, float] = ("", 0.0)
_TOKEN_TTL = 1500.0  # Refresh OAuth access token at most once every 25 min


def kaggle_env(force_refresh: bool = False) -> dict[str, str]:
    global _CACHED_TOKEN
    env = os.environ.copy()
    tok_val, tok_ts = _CACHED_TOKEN
    now = time.monotonic()
    if force_refresh or not tok_val or (now - tok_ts) >= _TOKEN_TTL:
        tok = subprocess.run(["kaggle", "auth", "print-access-token"], text=True, capture_output=True, timeout=30)
        if tok.returncode == 0 and tok.stdout.strip():
            tok_val = tok.stdout.strip()
            _CACHED_TOKEN = (tok_val, now)
    if tok_val:
        env["KAGGLE_API_TOKEN"] = tok_val
    return env


def invoke(*command: str) -> str:
    result = subprocess.run(["kaggle", *command], text=True, capture_output=True, timeout=60, env=kaggle_env(False))
    if result.returncode:
        msg = (result.stderr or result.stdout).strip()
        if "Permission" in msg or "Authentication" in msg or "401" in msg:
            result = subprocess.run(["kaggle", *command], text=True, capture_output=True, timeout=60, env=kaggle_env(True))
            if result.returncode == 0:
                return result.stdout
            msg = (result.stderr or result.stdout).strip()
        raise RuntimeError(msg)
    return result.stdout


def monitor(kernel: str, version: int, dest: Path, expected: int, timeout_s: int):
    deadline = time.monotonic() + timeout_s
    dest.mkdir(parents=True, exist_ok=True)
    failures = 0
    last = None
    while time.monotonic() < deadline:
        try:
            response = invoke("kernels", "status", kernel)
            match = STATE.search(response)
            if not match or match[1] not in ACTIVE | TERMINAL:
                raise RuntimeError(f"Unexpected Kaggle status: {response.strip()}")
            state = match[1]
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failures += 1
            if failures == 12:
                raise RuntimeError(f"Twelve consecutive Kaggle status failures: {exc}") from exc
            print(f"Kaggle status retry {failures}/12: {str(exc)[:180]}", flush=True)
            time.sleep(min(60, 5 * failures))
            continue
        failures = 0
        if state != last:
            print(f"{kernel} {state}", flush=True)
            last = state
        if state in TERMINAL:
            break
        time.sleep(60)
    else:
        raise TimeoutError(f"Monitoring timeout, last state {last}")

    (dest / "kaggle_state.json").write_text(json.dumps({"kernel": kernel, "version": version, "state": state}, indent=2))
    for attempt in range(5):
        try:
            output = invoke("kernels", "output", f"{kernel}/{version}", "-p", str(dest), "-o")
            print(output.strip(), flush=True)
            if state == "COMPLETE":
                meta = json.loads((dest / "run_meta.json").read_text())
                lines = (dest / "per_sample.jsonl").read_text().splitlines()
                ids = {json.loads(line)["sample"]["sample_id"] for line in lines}
                if len(lines) != expected or len(ids) != expected or meta["n"] != expected:
                    raise RuntimeError(f"Incomplete prediction file: got {len(lines)}, expected {expected}")
            break
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if attempt == 4:
                raise
            print(f"Output retry {attempt + 1}/5: {exc}", flush=True)
            time.sleep(8 * (attempt + 1))
    if state != "COMPLETE":
        raise RuntimeError(f"Kaggle ended in {state}. Saved available outputs to {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--version", default=1, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expected", required=True, type=int)
    ap.add_argument("--timeout", default=10800, type=int)
    args = ap.parse_args()
    monitor(args.kernel, args.version, args.out, args.expected, args.timeout)
