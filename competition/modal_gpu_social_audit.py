"""Validate and audit private GPU price/evidence inputs in the required Halo image."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("halo-gpu-social-audit")
repo = Path(__file__).resolve().parents[1]
work = repo.parent
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(repo, "/workspace", ignore=modal.FilePatternMatcher.from_file(repo / ".dockerignore"))
    .add_local_dir(work / "grounding-corpus/raw", "/input/original")
    .add_local_file(work / "grounding-corpus/normalized/documents.jsonl", "/input/original-documents.jsonl")
    .add_local_dir(work / "gpu-social-study/raw", "/input/new")
    .add_local_dir(work / "historical-price-intake/raw", "/input/historical")
    .add_local_file(work / "compute-forecast-source/results/value-v5/runs/43757456253/study.json", "/input/value-v5-study.json")
    .add_local_file(work / "gpu-social-study/downloads/upstream-receipts.json", "/input/upstream-receipts.json")
    .add_local_file(work / "gpu-social-study/archive-reviews.json", "/input/archive-reviews.json")
    .add_local_file(work / "gpu-social-study/official-submission-template.yaml", "/input/submission-template.yaml")
)
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)
retained = modal.Volume.from_name("compute-forecast-data", version=2)


def _run(command: list[str], log) -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    if process.wait():
        raise RuntimeError(f"Command failed; retained log: {log.name}")


@app.function(
    image=image, cpu=4, memory=32768, timeout=1800,
    volumes={"/mnt/halo": volume, "/retained": retained.with_mount_options(read_only=True)},
)
def audit() -> dict:
    os.chdir("/workspace")
    volume.reload()
    Path("/mnt/halo/tmp").mkdir(exist_ok=True)
    if shutil.disk_usage("/mnt/halo").free < 2_000_000_000:
        raise RuntimeError("Insufficient free storage for bounded source audit")
    directory = Path("/mnt/halo/social-forecast/halo-social-forecast-v1/audits") / f"audit-{time.time_ns()}"
    directory.mkdir(parents=True)
    output = directory / "data"
    try:
        with (directory / "validation.log").open("w") as log:
            _run(["ruff", "check", "competition"], log)
            _run([
                "python", "-m", "unittest", "discover", "-s", "competition", "-p", "test_*.py", "-v",
            ], log)
            _run([
                "python", "-c",
                "import yaml; from pathlib import Path\n"
                "a,b=[yaml.safe_load(Path(p).read_text()) for p in ['competition/submission.yaml','/input/submission-template.yaml']]\n"
                "def check(a,b,p=''):\n"
                " if p=='extra': assert isinstance(a,dict) and all(isinstance(x,str) for x in a.values()),p\n"
                " elif isinstance(b,dict):\n"
                "  assert isinstance(a,dict) and a.keys()==b.keys(),p\n"
                "  for k in b: check(a[k],b[k],p+'.'+k if p else k)\n"
                " elif b is None: assert a is None or type(a) in (int,float),p\n"
                " else: assert type(a) is type(b),p\n"
                "check(a,b); assert a['final_review'] is False; print('Manifest schema verified')",
            ], log)
            _run([
                "python", "-m", "competition.gpu_social_audit_run",
                "--output-dir", str(output), "--raw-original", "/input/original",
                "--original-index", "/input/original-documents.jsonl", "--raw-new", "/input/new",
                "--raw-historical", "/input/historical", "--legacy-study", "/input/value-v5-study.json",
                "--upstream-receipts", "/input/upstream-receipts.json",
                "--upstream-dir", "/retained/phase3-history/upstream/d88016f5bd0e40169f22939c68b5ae12",
                "--archive-reviews", "/input/archive-reviews.json",
            ], log)
        result = {"run_dir": str(directory), "summary": json.loads((output / "coverage-audit.json").read_bytes())}
        (directory / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    sys.stdout.write(json.dumps(audit.remote(), indent=2) + "\n")
