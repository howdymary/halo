"""Run the bounded, independent GPU social-study pipeline on CPU; deploy its UTC schedules."""

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

app = modal.App("halo-gpu-social-study")
repo = Path(__file__).resolve().parents[1]
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(repo, "/workspace", ignore=modal.FilePatternMatcher.from_file(repo / ".dockerignore"))
)
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)
ROOT = "/mnt/halo/social-forecast"
CONFIG = "/workspace/competition/gpu_social_study_config.json"
PROVIDER_WORKER = "halo-gpu-provider-history-v3"
PROVIDER_DISPATCH_START = datetime(2026, 12, 8, tzinfo=UTC)
PROVIDER_DISPATCH_END = datetime(2027, 8, 14, tzinfo=UTC)
NATIVE_ASK_WORKER = "halo-gpu-native-ask-monitor-v1"
NATIVE_ASK_DISPATCH_START = datetime(2026, 12, 8, tzinfo=UTC)
NATIVE_ASK_DISPATCH_END = datetime(2027, 2, 10, tzinfo=UTC)


def _run_job(action: str, arguments: list[str] | None = None, payload: dict | None = None) -> dict:
    os.chdir("/workspace")
    volume.reload()
    config = json.loads(Path(CONFIG).read_bytes())
    now = datetime.now(UTC)
    budget_action = arguments[0] if action == "budget" and arguments else None
    starts_new_work = action in ("collect", "issue", "register-pilot", "ingest") or (
        action == "budget" and budget_action == "reserve"
    )
    if starts_new_work and now >= datetime.fromisoformat(config["collection_stop_at"].replace("Z", "+00:00")):
        return {"status": "stopped", "checked_at": now.isoformat()}
    directory = Path(ROOT) / config["study_id"] / "jobs" / (action + "-" + str(time.time_ns()))
    directory.mkdir(parents=True)
    Path("/mnt/halo/tmp").mkdir(exist_ok=True)
    command = ["python", "-m", "competition.gpu_social_runner", "--root", ROOT, "--config", CONFIG, "--action", action]
    if action == "budget":
        command = ["python", "-m", "competition.gpu_social_budget"] + (arguments or []) + ["--root", ROOT]
    else:
        command.extend(arguments or [])
    if payload is not None:
        if action != "ingest":
            raise ValueError("Payload only accepted for external-source ingestion")
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        if len(encoded) > 2_000_000:
            raise ValueError("External batch exceeds the configured byte limit")
        source = directory / "external-input.json"
        source.write_bytes(encoded)
        command.extend(["--input", str(source)])
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=300)
        (directory / "stdout.log").write_text(process.stdout)
        (directory / "stderr.log").write_text(process.stderr)
        (directory / "execution.json").write_text(json.dumps({
            "action": action, "started_at": now.isoformat(), "completed_at": datetime.now(UTC).isoformat(),
            "returncode": process.returncode,
            "config_sha256": hashlib.sha256(Path(CONFIG).read_bytes()).hexdigest(),
            "implementation_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in Path("/workspace/competition").glob("gpu_social_*.py")
            },
        }, indent=2) + "\n")
        if process.returncode:
            raise RuntimeError(f"Study {action} failed; private logs: {directory}")
        result = json.loads(process.stdout)
        return {"job_dir": str(directory), "result": result}
    finally:
        volume.commit()


def resolve_scheduled_action(now: datetime) -> tuple[str, str] | None:
    slot = 10 if now.minute < 20 else 30
    if (now.hour, slot) == (17, 10) and PROVIDER_DISPATCH_START <= now < PROVIDER_DISPATCH_END:
        return "provider_history", "capture"
    if NATIVE_ASK_DISPATCH_START <= now < NATIVE_ASK_DISPATCH_END:
        native_action = {(0, 30): "settle", (19, 30): "issue"}.get((now.hour, slot))
        if native_action:
            return "native_ask", native_action
    action = {(0, 10): "settle", (17, 30): "collect", (19, 10): "issue"}.get((now.hour, slot))
    return ("index", action) if action else None


@app.function(
    image=image, cpu=(0.125, 0.125), memory=(256, 256), timeout=1200,
    startup_timeout=60, scaledown_window=60, max_containers=1,
    schedule=modal.Cron("10,30 0,17,19 * * *"),
)
def scheduled_tick() -> dict:
    # The provider worker uses a formerly idle tick and its own locked source root.
    now = datetime.now(UTC)
    route = resolve_scheduled_action(now)
    if route is None:
        return {"status": "unused_schedule_slot", "checked_at": now.isoformat()}
    owner, action = route
    if owner == "provider_history":
        return modal.Function.from_name(PROVIDER_WORKER, "run").remote(action, "all")
    if owner == "native_ask":
        return modal.Function.from_name(NATIVE_ASK_WORKER, "run").remote(action)
    return command.remote(action)


@app.function(image=image, cpu=1, memory=4096, timeout=420, max_containers=1, volumes={"/mnt/halo": volume})
def command(action: str, arguments: list[str] | None = None, payload: dict | None = None) -> dict:
    if action not in ("register-pilot", "status", "ingest", "budget", "collect", "issue", "settle"):
        raise ValueError("Unknown study command")
    return _run_job(action, arguments, payload)


@app.function(image=image, cpu=2, memory=8192, timeout=600, volumes={"/mnt/halo": volume})
def validate() -> dict:
    os.chdir("/workspace")
    volume.reload()
    directory = Path(ROOT) / "halo-social-forecast-v1" / "validation" / str(time.time_ns())
    directory.mkdir(parents=True)
    try:
        with (directory / "validation.log").open("w") as log:
            for args in (["ruff", "check", "competition"], ["python", "-m", "unittest", "discover", "-s", "competition", "-p", "test_*.py", "-v"]):
                process = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=500)
                if process.returncode:
                    raise RuntimeError(f"Validation failed: {directory}")
        return {"status": "passed", "validation_dir": str(directory)}
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    action: str = "status", external_input: str = "", source_kind: str = "x", budget_arguments: str = "",
    deployed: bool = False,
):
    # Automation must use the shared deployed worker, rather than a fresh app's independent pool.
    worker = modal.Function.from_name("halo-gpu-social-study", "command") if deployed else command
    if action == "validate":
        validator = modal.Function.from_name("halo-gpu-social-study", "validate") if deployed else validate
        result = validator.remote()
    else:
        payload = json.loads(Path(external_input).read_bytes()) if external_input else None
        arguments = ["--source-kind", source_kind] if action == "ingest" else None
        if action == "budget":
            arguments = json.loads(budget_arguments)
            if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
                raise ValueError("Budget arguments must be a JSON string array")
        result = worker.remote(action, arguments, payload)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
