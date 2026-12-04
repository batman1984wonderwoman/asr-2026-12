"""Wait for a private Kaggle run, archive outputs, and validate completeness."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

STATE = re.compile(r'has status\s+"?(?:[\w]+\.)?([A-Z_]+)"?')
ACTIVE = {"QUEUED", "RUNNING"}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED", "DEADLINE_EXCEEDED"}


def invoke(*command):
    result = subprocess.run(["kaggle", *command], text=True, capture_output=True, timeout=55)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result.stdout


def monitor(kernel, version, dest, expected, timeout_s):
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
            if failures == 8:
                raise RuntimeError(f"Eight consecutive Kaggle status failures: {exc}") from exc
            print(f"Kaggle status retry {failures}/8: {exc}", flush=True)
            time.sleep(min(45, 4 * failures))
            continue
        failures = 0
        if state != last:
            print(f"{kernel} {state}", flush=True)
            last = state
        if state in TERMINAL:
            break
        time.sleep(35)
    else:
        raise TimeoutError(f"Monitoring timeout, last state {last}")

    with (dest / "kaggle_state.json").open("w") as f:
        json.dump({"kernel": kernel, "version": version, "state": state}, f, indent=2)
    for attempt in range(5):
        try:
            output = invoke("kernels", "output", f"{kernel}/{version}", "-p", str(dest), "-o")
            print(output.strip(), flush=True)
            if state == "COMPLETE":
                meta = json.loads((dest / "run_meta.json").read_text())
                lines = (dest / "per_sample.jsonl").read_text().splitlines()
                ids = {json.loads(line)["sample"]["sample_id"] for line in lines}
                if len(lines) != expected or len(ids) != expected or meta["n"] != expected:
                    raise RuntimeError(f"Incomplete or duplicated prediction file, expected {expected}")
            break
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if attempt == 4:
                raise
            print(f"Output retry {attempt + 1}/5: {exc}", flush=True)
            time.sleep(8 * (attempt + 1))
    if state != "COMPLETE":
        raise RuntimeError(f"Kaggle ended in {state}. Saved available outputs to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel")
    parser.add_argument("--version", default=1, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=int)
    parser.add_argument("--timeout", default=7200, type=int)
    args = parser.parse_args()
    monitor(args.kernel, args.version, args.out, args.expected, args.timeout)
