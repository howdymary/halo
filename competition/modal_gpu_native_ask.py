"""Unscheduled private native-ask worker; the existing dispatcher owns its UTC ticks."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "halo-gpu-native-ask-monitor-v1"
ROOT = "/mnt/halo/native-ask-monitor-v1"
HISTORY_ROOT = "/mnt/halo/provider-history-v3"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
app = modal.App(APP_NAME)
repo = Path(__file__).resolve().parents[1]
image = (
    modal.Image.from_registry(IMAGE).entrypoint([]).env({"PYTHONPATH": "/workspace", "PYTHONDONTWRITEBYTECODE": "1"})
)
FILES = (
    "gpu_native_ask_monitor.py",
    "gpu_native_ask_cohort.json",
    "gpu_native_ask_protocol.json",
    "modal_gpu_native_ask.py",
    "test_gpu_native_ask.py",
)
for filename in FILES:
    image = image.add_local_file(repo / "competition" / filename, "/workspace/competition/" + filename)
image = image.add_local_file(repo / "pyproject.toml", "/workspace/pyproject.toml")
volume = modal.Volume.from_name("halo-competition-howdymary", version=2)


def _commit_issuance(monitor, result):
    volume.commit()
    return monitor.record_issue_commit(Path(ROOT), result, monitor.clock())


def _emit_hash_event(monitor, result):
    event = monitor.completed_hash_event(Path(ROOT), Path(HISTORY_ROOT), result, modal.current_function_call_id())
    sys.stdout.write(json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()
    path = monitor.retain_hash_log_event(Path(ROOT), result, event)
    return {**result, "hash_log_event_receipt_sha256": monitor.sha(path)}


@app.function(
    image=image,
    cpu=(1, 1),
    memory=(2048, 2048),
    timeout=120,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    scaledown_window=60,
    volumes={"/mnt/halo": volume},
)
def run(action: str = "status") -> dict:
    """Root reviews/commits before initialize/deploy; no schedules or HTTP are defined here."""
    # The packaging host must not import project runtime code.
    from competition import gpu_native_ask_monitor as monitor  # noqa: PLC0415

    volume.reload()
    os.chdir("/workspace")
    try:
        if action == "validate":
            directory = Path("/mnt/halo/native-ask-validation") / str(time.time_ns())
            directory.mkdir(parents=True)
            with (directory / "tests.log").open("x") as log:
                for command in (
                    ["ruff", "check", *["competition/" + name for name in FILES if name.endswith(".py")]],
                    ["python", "-m", "unittest", "competition.test_gpu_native_ask", "-v"],
                ):
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=100)
                    if result.returncode:
                        return {"status": "validation_failed", "log_dir": str(directory), "gpu_requested": False}
            return {
                "status": "validation_passed",
                "log_dir": str(directory),
                "gpu_requested": False,
                "source_HTTP_requests": 0,
                "models_called": 0,
            }
        if action == "initialize":
            return monitor.initialize(Path(ROOT), Path(HISTORY_ROOT))
        if action in {"issue", "settle"}:
            result = monitor.execute(Path(ROOT), Path(HISTORY_ROOT), action)
            if action == "issue" and result.get("status") == "issued":
                result = _commit_issuance(monitor, result)
            if result.get("status") in {"issued", "settled"}:
                volume.commit()  # the event refers to already durable forecast/receipt or settlement bytes
                result = _emit_hash_event(monitor, result)
            return result
        if action == "status":
            return monitor.status(Path(ROOT), Path(HISTORY_ROOT))
        raise ValueError("Choose initialize/status/validate/issue/settle")
    finally:
        volume.commit()


@app.local_entrypoint()
def main(action: str = "status"):
    sys.stdout.write(json.dumps(run.remote(action), indent=2, allow_nan=False) + "\n")
