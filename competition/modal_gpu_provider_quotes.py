"""Run separate bounded provider-native quote capture or its CPU checks; no schedules."""

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

app = modal.App("halo-gpu-provider-quotes")
repo = Path(__file__).resolve().parents[1]
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(repo, "/workspace", ignore=modal.FilePatternMatcher.from_file(repo / ".dockerignore"))
)
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)
ROOT = "/mnt/halo/provider-quotes"


@app.function(
    image=image, cpu=4, memory=16384, timeout=900, retries=0, max_containers=1, volumes={"/mnt/halo": volume}
)
def run(action: str = "validate", providers: str = "both") -> dict:
    if action not in ("validate", "collect") or providers not in ("azure", "aws", "both", "lium", "all"):
        raise ValueError("Choose validate/collect and azure/aws/both/lium/all")
    os.chdir("/workspace")
    volume.reload()
    Path("/mnt/halo/tmp").mkdir(exist_ok=True)
    directory = Path(ROOT) / "jobs" / (action + "-" + str(time.time_ns()))
    directory.mkdir(parents=True)
    started = datetime.now(UTC).isoformat()
    commands = [["python", "-m", "competition.gpu_provider_quotes", "--root", ROOT, "--providers", providers]]
    if action == "validate":
        commands = [
            [
                "ruff",
                "check",
                "competition/gpu_provider_quotes.py",
                "competition/test_gpu_provider_quotes.py",
                "competition/modal_gpu_provider_quotes.py",
            ],
            ["python", "-m", "unittest", "competition.test_gpu_provider_quotes", "-v"],
            ["pytest", "-m", "cpu", "tests/cpu/conventions", "-q"],
        ]
    results = []
    commands_started = time.monotonic()
    try:
        for index, command in enumerate(commands):
            remaining_seconds = max(1, int(750 - (time.monotonic() - commands_started)))
            try:
                process = subprocess.run(command, text=True, capture_output=True, timeout=remaining_seconds)
            except subprocess.TimeoutExpired as error:
                for stream_name in ("stdout", "stderr"):
                    output = getattr(error, stream_name) or ""
                    if isinstance(output, bytes):
                        output = output.decode(errors="replace")
                    (directory / (str(index) + "-" + stream_name + ".log")).write_text(output)
                results.append(
                    {"command": command, "returncode": None, "status": "timeout", "timeout_seconds": remaining_seconds}
                )
                raise RuntimeError("Provider quote job timed out; retained logs at " + str(directory)) from error
            (directory / (str(index) + "-stdout.log")).write_text(process.stdout)
            (directory / (str(index) + "-stderr.log")).write_text(process.stderr)
            results.append({"command": command, "returncode": process.returncode})
            if process.returncode:
                raise RuntimeError("Provider quote job failed; retained logs at " + str(directory))
        result = json.loads(process.stdout) if action == "collect" else {"status": "passed", "checks": len(results)}
        return {"job_dir": str(directory), "result": result}
    finally:
        (directory / "execution.json").write_text(
            json.dumps(
                {
                    "action": action,
                    "providers": providers,
                    "started_at": started,
                    "completed_at": datetime.now(UTC).isoformat(),
                    "commands": results,
                    "all_commands_completed": bool(results) and all(item["returncode"] == 0 for item in results),
                    "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
                    "resources": {"cpu": 4, "memory_mib": 16384, "function_timeout_seconds": 900},
                    "commands_wall_budget_seconds": 750,
                    "gpu_requested": False,
                    "implementation_sha256": {
                        name: hashlib.sha256((Path("/workspace/competition") / name).read_bytes()).hexdigest()
                        for name in (
                            "gpu_provider_quotes.py",
                            "test_gpu_provider_quotes.py",
                            "modal_gpu_provider_quotes.py",
                            "new_provider_specs.json",
                        )
                    },
                    "locked_study_modified": False,
                },
                indent=2,
            )
            + "\n"
        )
        volume.commit()


@app.local_entrypoint()
def main(action: str = "validate", providers: str = "both"):
    sys.stdout.write(json.dumps(run.remote(action, providers), indent=2) + "\n")
