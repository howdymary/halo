"""Extract a private, provenance-backed X feed inside the official Halo CPU image."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

app = modal.App("halo-gpu-x-feed")
repo = Path(__file__).resolve().parents[1]
work = repo.parent
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(repo, "/workspace", ignore=modal.FilePatternMatcher.from_file(repo / ".dockerignore"))
    .add_local_dir(work / "grounding-corpus/raw", "/input/original")
    .add_local_dir(work / "gpu-social-study/raw", "/input/new")
    .add_local_dir(work / "gpu-social-study/current-x", "/input/current")
    .add_local_dir(work / "gpu-social-study/daily", "/input/daily")
)
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)
FEED_ROOT = Path("/mnt/halo/social-forecast/halo-social-forecast-v1/feeds")
MAX_INPUT_FILES = 2000
MAX_INPUT_BYTES = 100_000_000


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")


def _retain_inputs(directory: Path) -> tuple[list[Path], dict]:
    retained, manifest, total_bytes = [], [], 0
    for name in ("original", "new", "current", "daily"):
        source = Path("/input") / name
        target = directory / "raw" / name
        target.mkdir(parents=True)
        retained.append(target)
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError("Symlinked feed inputs are not supported")
            if not path.is_file() or path.suffix.lower() != ".json":
                continue
            size = path.stat().st_size
            total_bytes += size
            if len(manifest) >= MAX_INPUT_FILES or total_bytes > MAX_INPUT_BYTES:
                raise ValueError("Feed inputs exceed the bounded file/byte budget")
            relative = path.relative_to(source)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            manifest.append({
                "source_group": name,
                "raw_file": str(destination.relative_to(directory)),
                "bytes": size,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            })
    return retained, {
        "schema_version": 1,
        "retained_at": datetime.now(UTC).isoformat(),
        "timestamp_interpretation": "Retention time only; source publication and capture vintages require separate proof.",
        "files": manifest,
        "total_files": len(manifest),
        "total_bytes": total_bytes,
    }


def _run(arguments: list[str], log, timeout: int) -> None:
    process = subprocess.run(arguments, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    log.flush()
    if process.returncode:
        raise RuntimeError(f"Feed command failed; private log: {log.name}")


@app.function(image=image, cpu=2, memory=4096, timeout=720, max_containers=1, volumes={"/mnt/halo": volume})
def extract() -> dict:
    os.chdir("/workspace")
    volume.reload()
    Path("/mnt/halo/tmp").mkdir(exist_ok=True)
    directory = FEED_ROOT / f"feed-{time.time_ns()}"
    directory.mkdir(parents=True)
    try:
        with (directory / "validation.log").open("w") as log:
            _run([
                "ruff", "check", "competition/gpu_x_feed.py", "competition/test_gpu_x_feed.py",
                "competition/modal_gpu_x_feed.py",
            ], log, 60)
            _run(["python", "-m", "unittest", "competition.test_gpu_x_feed", "-v"], log, 180)
            raw_directories, provenance = _retain_inputs(directory)
            _write_json(directory / "input-provenance.json", provenance)
            output = directory / "extracted"
            arguments = ["python", "-m", "competition.gpu_x_feed"]
            for raw_directory in raw_directories:
                arguments.extend(["--raw-dir", str(raw_directory)])
            arguments.extend(["--output-dir", str(output)])
            _run(arguments, log, 300)
        feed = json.loads((output / "feed.json").read_bytes())
        _write_json(directory / "compact-feed.json", feed)
        summary = json.loads((output / "summary.json").read_bytes())
        if len(json.dumps(summary).encode()) > 32_000:
            raise ValueError("Feed summary is not compact enough to return")
        result = {
            "status": "completed",
            "run_dir": str(directory),
            "feed_file": str(directory / "compact-feed.json"),
            "feed_sha256": hashlib.sha256((directory / "compact-feed.json").read_bytes()).hexdigest(),
            "provenance_file": str(directory / "input-provenance.json"),
            "provenance_sha256": hashlib.sha256((directory / "input-provenance.json").read_bytes()).hexdigest(),
            "manifest_file": str(output / "manifest.json"),
            "private_provenance_file": str(output / "private-provenance.json"),
            "private_provenance_sha256": hashlib.sha256((output / "private-provenance.json").read_bytes()).hexdigest(),
            "source_files": provenance["total_files"],
            "source_bytes": provenance["total_bytes"],
            "summary": summary,
            "implementation_sha256": {
                name: hashlib.sha256((Path("/workspace/competition") / name).read_bytes()).hexdigest()
                for name in ("gpu_x_feed.py", "test_gpu_x_feed.py", "modal_gpu_x_feed.py")
            },
        }
        _write_json(directory / "extraction.json", result)
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    sys.stdout.write(json.dumps(extract.remote(), indent=2) + "\n")
