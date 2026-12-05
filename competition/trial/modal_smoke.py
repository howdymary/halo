"""Run a bounded Halo training check on one Modal H100."""

import ast
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("halo-competition-qwen3-smoke")
repo_root = Path(__file__).resolve().parents[2]
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(
        repo_root,
        "/workspace",
        ignore=modal.FilePatternMatcher.from_file(repo_root / ".dockerignore"),
    )
)
volume = modal.Volume.from_name("halo-competition-howdymary", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200, volumes={"/mnt/halo": volume})
def smoke() -> dict:
    root = Path("/mnt/halo")
    for subdir in ("hf/datasets", "tmp", "logs", "checkpoints"):
        (root / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    subprocess.run(["df", "-h", str(root)], check=True)
    subprocess.run(["free", "-h"], check=True)
    subprocess.run(["nvidia-smi"], check=True)
    if os.statvfs(root).f_bavail * os.statvfs(root).f_frsize < 25 * 1024**3:
        raise RuntimeError("The persistent volume needs at least 25 GiB free.")
    dataset_dir = root / f"evidence-json-{time.time_ns()}"
    checks = [
        [
            "ruff",
            "check",
            "competition/trial/modal_smoke.py",
            "competition/trial/evidence_json.py",
            "competition/trial/test_evidence_json.py",
        ],
        ["python", "-m", "unittest", "competition.trial.test_evidence_json", "-v"],
        [
            "python",
            "competition/trial/evidence_json.py",
            "generate",
            "--output-dir",
            str(dataset_dir),
            "--train-count",
            "256",
            "--dev-count",
            "32",
            "--test-count",
            "32",
        ],
    ]
    with (root / "logs/preflight.log").open("w") as log:
        for check in checks:
            checked = subprocess.run(check, capture_output=True, text=True)
            log.write(checked.stdout + checked.stderr)
            sys.stdout.write(checked.stdout + checked.stderr)
            sys.stdout.flush()
            if checked.returncode:
                volume.commit()
                raise RuntimeError(f"Preflight failed: {check}; see /mnt/halo/logs/preflight.log.")
    started = time.monotonic()
    losses = []
    command = ["python", "scripts/training/sft.py", "competition/trial/qwen3-smoke.yaml"]
    log_path = root / "logs/qwen3-smoke.log"
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
                if "Could not find response key" in line:
                    process.terminate()
                    raise RuntimeError("The assistant marker failed to match a training row.")
                if "'loss':" in line:
                    value = line.split("'loss':", 1)[1].split(",", 1)[0].strip()
                    loss = float(ast.literal_eval(value))
                    if not math.isfinite(loss):
                        process.terminate()
                        raise RuntimeError("Training reported a nonfinite loss.")
                    losses.append(loss)
            rc = process.wait()
        if rc:
            raise RuntimeError(f"Halo training exited with code {rc}; see {log_path}.")
        if len(losses) != 5:
            raise RuntimeError(f"Expected five measured training losses; found {len(losses)}.")
        result = {
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "steps": 5,
            "hardware": "H100",
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "losses": losses,
            "log": str(log_path),
            "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            "dataset_dir": str(dataset_dir),
        }
        (root / "logs/qwen3-smoke.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        volume.commit()


@app.function(image=image, cpu=4, memory=32768, timeout=1200, volumes={"/mnt/halo": volume})
def conventions() -> None:
    """Keep the full Halo convention suite separate from the single-GPU training check."""
    destination = Path("/mnt/halo/logs/conventions.log")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("w") as log:
            result = subprocess.run(
                ["pytest", "-m", "cpu", "tests/cpu/conventions"],
                cwd="/workspace",
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        sys.stdout.write(destination.read_text())
        if result.returncode:
            raise RuntimeError(f"Halo convention checks failed; see {destination}.")
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=600, volumes={"/mnt/halo": volume})
def baseline() -> dict:
    root = Path("/mnt/halo")
    os.chdir("/workspace")
    smoke_result = json.loads((root / "logs/qwen3-smoke.json").read_text())
    try:
        subprocess.run(["python", "-m", "unittest", "competition.trial.test_evidence_json", "-v"], check=True)
        subprocess.run(["ruff", "check", "competition"], check=True)
        subprocess.run(
            [
                "python",
                "-m",
                "competition.trial.evaluate_model",
                "--model",
                "Qwen/Qwen3-4B-Instruct-2507",
                "--dataset",
                str(Path(smoke_result["dataset_dir"]) / "dev.jsonl"),
                "--predictions",
                str(root / "eval/base.jsonl"),
                "--metrics",
                str(root / "eval/base-metrics.json"),
                "--max-records",
                "32",
            ],
            check=True,
        )
        return json.loads((root / "eval/base-metrics.json").read_text())
    finally:
        volume.commit()


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(smoke.remote(), indent=2) + "\n")
