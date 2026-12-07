"""Validate and preserve a private GPU evidence corpus in the official Halo image."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("halo-gpu-grounding-data")
repo_root = Path(__file__).resolve().parents[1]
raw_root = repo_root.parent / "grounding-corpus/raw"
image_name = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
image = (
    modal.Image.from_registry(image_name)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(repo_root, "/workspace", ignore=modal.FilePatternMatcher.from_file(repo_root / ".dockerignore"))
    .add_local_dir(raw_root, "/input/raw")
)
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)


def _run(command: list[str], log) -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    if process.wait():
        raise RuntimeError(f"Command failed: {command}; see {log.name}")


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes={"/mnt/halo": volume})
def prepare() -> dict:
    os.chdir("/workspace")
    destination = Path("/mnt/halo/grounding") / f"capture-{time.time_ns()}"
    destination.mkdir(parents=True)
    subprocess.run(["df", "-h", str(destination)], check=True)
    subprocess.run(["free", "-h"], check=True)
    try:
        shutil.copytree("/input/raw", destination / "raw")
        with (destination / "validation.log").open("w") as log:
            _run(["ruff", "check", "competition"], log)
            _run(["python", "-m", "unittest", "competition.test_gpu_grounding_corpus", "-v"], log)
            _run(
                [
                    "python",
                    "-m",
                    "competition.gpu_grounding_corpus",
                    "--input-dir",
                    str(destination / "raw"),
                    "--output-dir",
                    str(destination / "normalized"),
                    "--export-x-ids",
                ],
                log,
            )
        coverage = json.loads((destination / "normalized/coverage.json").read_text())
        manifest = json.loads((destination / "normalized/manifest.json").read_text())
        result = {
            "volume": "halo-competition-howdymary",
            "destination": str(destination),
            "image": image_name,
            "hardware": "CPU only; no GPU training or model comparison was run",
            "coverage": coverage,
            "input_manifest_sha256": manifest["input_manifest_sha256"],
            "normalized_manifest_sha256": hashlib.sha256(
                (destination / "normalized/manifest.json").read_bytes()
            ).hexdigest(),
            "implementation_sha256": {
                name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                for name in (
                    "competition/gpu_grounding_corpus.py",
                    "competition/test_gpu_grounding_corpus.py",
                    "competition/modal_grounding_data.py",
                )
            },
            "validation_log_sha256": hashlib.sha256((destination / "validation.log").read_bytes()).hexdigest(),
            "supervised_examples": 0,
            "interpretation": "Retained source candidates with duplicate groups and provisional splits; source authenticity, relevance, rights and labels still require review",
        }
        (destination / "preparation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(prepare.remote(), indent=2, allow_nan=False) + "\n")
