"""Separate bounded provider history; deployment is a deliberate operator step."""

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "halo-gpu-provider-history-v2"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
ROOT = "/mnt/halo/provider-quotes"  # existing manual captures stay separate
HISTORY_ROOT = "/mnt/halo/provider-history-v2"
DAY_CLAIMS = "halo-gpu-provider-history-v2-day-claims"
STOP = datetime(2027, 8, 13, tzinfo=UTC)
app = modal.App(APP_NAME)
repo = Path(__file__).resolve().parents[1]
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "TMPDIR": "/mnt/halo/tmp", "PYTHONDONTWRITEBYTECODE": "1"})
)
for filename in (
    "gpu_provider_quotes.py",
    "gpu_provider_history.py",
    "modal_gpu_provider_quotes.py",
    "test_gpu_provider_quotes.py",
    "test_gpu_provider_history.py",
    "new_provider_specs.json",
):
    image = image.add_local_file(repo / "competition" / filename, "/workspace/competition/" + filename)
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)


def _invoke(command: list[str], remaining: int) -> dict:
    started = time.monotonic()
    try:
        process = subprocess.run(command, text=True, capture_output=True, timeout=remaining)
        return {
            "command": command,
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
            "seconds": time.monotonic() - started,
        }
    except subprocess.TimeoutExpired as error:

        def text(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""

        return {
            "command": command,
            "returncode": None,
            "status": "timeout",
            "stdout": text(error.stdout),
            "stderr": text(error.stderr),
            "seconds": time.monotonic() - started,
        }


def _save_execution(directory: Path, action: str, started: str, commands: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, record in enumerate(commands):
        for stream in ("stdout", "stderr"):
            path = directory / f"command-{index}-{stream}.log"
            with path.open("x") as output:
                output.write(record[stream])
        summaries.append({key: value for key, value in record.items() if key not in {"stdout", "stderr"}})
    receipt = {
        "action": action,
        "started_at": started,
        "completed_at": datetime.now(UTC).isoformat(),
        "commands": summaries,
        "image_digest": IMAGE,
        "gpu_requested": False,
        "resources": {
            "cpu_request_and_limit": 1,
            "memory_mib_request_and_limit": 2048,
            "function_timeout_seconds": 180,
            "startup_timeout_seconds": 60,
            "scaledown_window_seconds": 60,
            "subprocess_wall_budget_seconds": 150,
        },
        "source_qualification_promoted": False,
        "locked_index_study_modified": False,
        "implementation_sha256": {
            name: hashlib.sha256((Path("/workspace/competition") / name).read_bytes()).hexdigest()
            for name in (
                "gpu_provider_quotes.py",
                "gpu_provider_history.py",
                "modal_gpu_provider_quotes.py",
                "new_provider_specs.json",
            )
        },
    }
    with (directory / "execution.json").open("x") as output:
        output.write(json.dumps(receipt, indent=2) + "\n")


def _retire() -> dict:
    directory = Path(HISTORY_ROOT)
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "retirement-requested.json"
    if not receipt.exists():
        with receipt.open("x") as stream:
            stream.write(
                json.dumps(
                    {
                        "requested_at": datetime.now(UTC).isoformat(),
                        "stop_utc": STOP.isoformat(),
                        "captured_evidence_deleted": False,
                        "app": APP_NAME,
                    }
                )
                + "\n"
            )
    volume.commit()
    # Only this independent provider app is stopped; the locked index app is untouched.
    modal.App.lookup(APP_NAME).stop()
    return {"status": "retirement_requested", "app": APP_NAME}


@app.function(
    image=image,
    cpu=(1, 1),
    memory=(2048, 2048),
    timeout=180,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    nonpreemptible=False,
    scaledown_window=60,
    schedule=modal.Cron("35 17 * * *", timezone="UTC"),
    volumes={"/mnt/halo": volume},
)
def run(action: str = "capture", providers: str = "both") -> dict:
    """Scheduled calls collect once; explicit initialize must follow reviewed source commit."""
    if action not in {"capture", "initialize", "status", "validate", "collect"}:
        raise ValueError("Choose capture/initialize/status/validate or legacy manual collect")
    if providers not in {"azure", "aws", "both", "lium", "all"}:
        raise ValueError("Unknown provider selection")
    os.chdir("/workspace")
    volume.reload()
    Path("/mnt/halo/tmp").mkdir(exist_ok=True)
    if action == "capture" and datetime.now(UTC) >= STOP:
        return _retire()
    commands = []
    started, wall = datetime.now(UTC).isoformat(), time.monotonic()
    directory = None
    history = ["python", "-m", "competition.gpu_provider_history", "--root", HISTORY_ROOT]

    def invoke(command):
        remaining = int(150 - (time.monotonic() - wall))
        if remaining <= 0:
            raise RuntimeError("Provider subprocess wall budget exhausted before the next command")
        record = _invoke(command, remaining)
        commands.append(record)
        if record["returncode"] != 0:
            raise RuntimeError("Provider subprocess failed or timed out; reservation/evidence remain retained")
        return json.loads(record["stdout"]) if record["stdout"].lstrip().startswith("{") else None

    try:
        if action == "capture":
            reservation = invoke(history + ["--action", "reserve"])
            if reservation["status"] != "reserved":
                return reservation
            directory = Path(HISTORY_ROOT) / "days" / reservation["day"] / "control" / str(time.time_ns())
            volume.commit()  # durable reservation precedes the first HTTP call
            claims = modal.Dict.from_name(DAY_CLAIMS)
            if not claims.put(
                reservation["day"],
                {"reservation_sha256": reservation["reservation_sha256"], "claimed_at": started},
                skip_if_exists=True,
            ):
                return {"status": "atomic_day_claim_already_exists", "day": reservation["day"], "http_started": False}
            result = invoke(
                history
                + [
                    "--action",
                    "collect",
                    "--day",
                    reservation["day"],
                    "--reservation-sha256",
                    reservation["reservation_sha256"],
                ]
            )
        elif action == "initialize":
            modal.Dict.from_name(DAY_CLAIMS, create_if_missing=True).hydrate()
            result = invoke(history + ["--action", "initialize"])
        elif action == "status":
            result = invoke(history + ["--action", "status"])
        else:
            directory = Path(ROOT) / "jobs" / (action + "-" + str(time.time_ns()))
            if action == "collect":
                result = invoke(
                    ["python", "-m", "competition.gpu_provider_quotes", "--root", ROOT, "--providers", providers]
                )
            else:
                invoke(
                    [
                        "ruff",
                        "check",
                        "competition/gpu_provider_quotes.py",
                        "competition/gpu_provider_history.py",
                        "competition/modal_gpu_provider_quotes.py",
                        "competition/test_gpu_provider_quotes.py",
                        "competition/test_gpu_provider_history.py",
                    ]
                )
                invoke(
                    [
                        "python",
                        "-m",
                        "unittest",
                        "competition.test_gpu_provider_quotes",
                        "competition.test_gpu_provider_history",
                        "-v",
                    ]
                )
                result = {"status": "provider_checks_passed", "upstream_conventions_repeated": False}
        return {"action": action, "result": result, "job_dir": str(directory) if directory else None}
    finally:
        if directory is None and any(item["returncode"] != 0 for item in commands):
            directory = Path(ROOT) / "jobs" / (action + "-failed-" + str(time.time_ns()))
        if directory is not None:
            _save_execution(directory, action, started, commands)
        volume.commit()


@app.local_entrypoint()
def main(action: str = "validate", providers: str = "both"):
    sys.stdout.write(json.dumps(run.remote(action, providers), indent=2) + "\n")
