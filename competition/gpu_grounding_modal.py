"""Control-plane launcher for native gates and preregistered matched comparisons.

No training or competition module is imported on the host. Runtime gates use
two SFT steps; registered requests enforce their separate development/final
phases, immutable source identity, fixed schedules and reserved budgets.
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
REMOTE = "/opt/halo-project"
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
IMAGE_DIGEST = "sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
IMAGE = "public.ecr.aws/whitecircle/halo@" + IMAGE_DIGEST
VOLUME_NAME = "halo-competition-howdymary"
ROOT = "/mnt/halo/gpu-grounding-runtime"
app = modal.App("halo-gpu-grounding-runtime")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": REMOTE,
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_DISABLED": "true",
        }
    )
)
# Explicit source allowlist prevents local credentials or retained datasets
# from entering the build context, and overrides the image's /workspace copy.
for directory in ("halo", "scripts", "jinja-templates"):
    image = image.add_local_dir(
        REPO / directory,
        REMOTE + "/" + directory,
        ignore=modal.FilePatternMatcher("**/__pycache__/**", "**/*.pyc"),
    )
for source in sorted(
    [*(REPO / "competition").glob("gpu_grounding*"), *(REPO / "competition").glob("test_gpu_grounding*")]
):
    if source.suffix in {".py", ".yaml"}:
        image = image.add_local_file(source, REMOTE + "/competition/" + source.name)
volume = modal.Volume.from_name(VOLUME_NAME, version=2)


def _source_identity() -> dict:
    digest = hashlib.sha256()
    roots = [REPO / name for name in ("halo", "scripts", "jinja-templates")]
    files = [path for root in roots for path in root.rglob("*") if path.is_file()]
    files.extend(
        path
        for pattern in ("gpu_grounding*", "test_gpu_grounding*")
        for path in (REPO / "competition").glob(pattern)
        if path.suffix in {".py", ".yaml"}
    )
    count = 0
    for path in sorted(files):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(str(path.relative_to(REPO)).encode() + b"\0" + path.read_bytes() + b"\0")
        count += 1
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    return {
        "git_commit": commit,
        "source_sha256": digest.hexdigest(),
        "source_files": count,
        "image_tag": IMAGE_TAG,
        "image_digest": IMAGE_DIGEST,
        "image_reference": IMAGE,
    }


@app.function(image=image, cpu=4, memory=16384, timeout=600, retries=0, volumes={"/mnt/halo": volume})
def prepare_dataset(source_identity: dict, seed: int = 17) -> dict:
    """Build and test a fresh dataset in the official image without a GPU."""
    if seed != 17:
        raise ValueError("Dataset seed is fixed at17; optimizer seeds must reuse the immutable dataset")
    volume.reload()
    os.chdir(REMOTE)
    run_dir = Path(ROOT) / "preparations" / str(time.time_ns())
    run_dir.mkdir(parents=True)
    dataset_dir = run_dir / "data"
    (Path("/mnt/halo") / "tmp").mkdir(parents=True, exist_ok=True)
    (run_dir / "source-identity.json").write_text(json.dumps(source_identity, indent=2) + "\n")
    commands = [
        ["python", "-m", "competition.gpu_grounding_data", "--output-dir", str(dataset_dir), "--seed", str(seed)]
    ]
    test_modules = ["competition." + path.stem for path in sorted(Path("competition").glob("test_gpu_grounding*.py"))]
    if test_modules:
        commands.append(["python", "-m", "unittest", *test_modules, "-v"])
    try:
        with (run_dir / "prepare.log").open("x") as log:
            for command in commands:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=500, check=False)
                if process.returncode:
                    raise RuntimeError(f"Dataset preparation/validation failed; see {run_dir}/prepare.log")
        result = {
            "dataset_dir": str(dataset_dir),
            "manifest": json.loads((dataset_dir / "manifest.json").read_text()),
            "test_modules_run": test_modules,
            "log": str(run_dir / "prepare.log"),
        }
        (run_dir / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        volume.commit()


@app.function(
    image=image,
    gpu="H200",
    cpu=(4, 20),
    memory=(131072, 131072),
    timeout=3000,
    retries=0,
    max_containers=1,
    volumes={"/mnt/halo": volume},
)
def runtime_gate(model: str, dataset_dir: str, source_identity: dict) -> dict:
    """One bounded gate; source/weight downloads count against the wall limit."""
    volume.reload()
    os.chdir(REMOTE)
    started = time.monotonic()
    run_dir = Path(ROOT) / (model + "-" + str(time.time_ns()))
    run_dir.mkdir(parents=True)
    for relative in ("hf/datasets", "tmp"):
        (Path("/mnt/halo") / relative).mkdir(parents=True, exist_ok=True)
    command = [
        "python",
        "-m",
        "competition.gpu_grounding_runtime",
        "--model",
        model,
        "--dataset-dir",
        dataset_dir,
        "--run-dir",
        str(run_dir),
    ]
    (run_dir / "source-identity.json").write_text(json.dumps(source_identity, indent=2) + "\n")
    outcome = {"run_dir": str(run_dir), "status": "failed", "resource": "1xH200 / 4 CPU / 128 GiB RAM"}
    try:
        with (run_dir / "gate.log").open("x") as log:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
            )

            def stream_output() -> None:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()

            reader = threading.Thread(target=stream_output, daemon=True)
            reader.start()
            try:
                # The main thread keeps a deadline even when loading emits no logs.
                process.wait(timeout=2850)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                reader.join()
                raise RuntimeError("Gate exceeded the 2,850-second subprocess budget") from None
            reader.join()
            if process.returncode:
                raise RuntimeError(f"Native Halo gate exited {process.returncode}; see {run_dir}/gate.log")
        outcome.update(status="passed", result=json.loads((run_dir / "gate-result.json").read_text()))
        return outcome
    finally:
        outcome["function_wall_seconds"] = time.monotonic() - started
        outcome["cost_note"] = (
            "Reserve $6 per gate within the $15 runtime envelope; this is a conservative estimate, "
            "not a measured bill. Verify Modal billing plus CPU/RAM/storage before main training."
        )
        (run_dir / "function-outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
        volume.commit()


@app.function(
    image=image,
    gpu="H200",
    cpu=(4, 20),
    memory=(131072, 131072),
    timeout=3600,
    retries=0,
    max_containers=1,
    volumes={"/mnt/halo": volume},
)
def development_evaluate(
    model_run: str,
    dataset_dir: str,
    source_identity: dict,
    adapter: bool = False,
    limit: int = 16,
) -> dict:
    """Evaluate a bounded development screen; never launch main training or final-test inference."""
    volume.reload()
    os.chdir(REMOTE)
    if limit not in {16, 240}:
        raise ValueError("Development limit must be16 or240")
    for value, root in ((model_run, ROOT), (dataset_dir, "/mnt/halo")):
        path = Path(value)
        if not path.is_absolute() or ".." in path.parts or not path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("Expected an existing run/dataset under the persistent volume")
    wrapper_dir = Path(ROOT) / "development" / str(time.time_ns())
    wrapper_dir.mkdir(parents=True)
    output_dir = wrapper_dir / "evaluation"
    (wrapper_dir / "source-identity.json").write_text(json.dumps(source_identity, indent=2) + "\n")
    command = [
        "python",
        "-m",
        "competition.gpu_grounding_native_eval",
        "--config",
        str(Path(model_run) / "resolved.yaml"),
        "--prompts",
        str(Path(dataset_dir) / "development.prompts.jsonl"),
        "--output-dir",
        str(output_dir),
        "--limit",
        str(limit),
    ]
    if adapter:
        command.extend(["--adapter", str(Path(model_run) / "adapter/checkpoint-2")])
    started = time.monotonic()
    outcome = {"status": "failed", "output_dir": str(output_dir), "model_run": model_run, "adapter": adapter}
    try:
        with (wrapper_dir / "evaluation.log").open("x") as log:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
            )

            def stream_output() -> None:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()

            reader = threading.Thread(target=stream_output, daemon=True)
            reader.start()
            try:
                process.wait(timeout=3400)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                reader.join()
                raise RuntimeError("Development evaluation exceeded its3,400-second process budget") from None
            reader.join()
            if process.returncode:
                raise RuntimeError(f"Development evaluation failed; see {wrapper_dir}/evaluation.log")
        outcome.update(status="completed", summary=json.loads((output_dir / "summary.json").read_text()))
        return outcome
    finally:
        outcome["function_wall_seconds"] = time.monotonic() - started
        (wrapper_dir / "function-outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
        volume.commit()


def _registered_execute(request: dict, source_identity: dict, timeout: int) -> dict:
    volume.reload()
    os.chdir(REMOTE)
    wrapper = Path(ROOT) / "registered-control" / str(time.time_ns())
    wrapper.mkdir(parents=True)
    if request["action"] == "register" and "output_dir" not in request:
        request = {**request, "output_dir": str(Path(ROOT) / "registrations" / wrapper.name)}
    (wrapper / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    (wrapper / "source-identity.json").write_text(json.dumps(source_identity, indent=2) + "\n")
    command = ["python", "-m", "competition.gpu_grounding_registered_run", "--request", str(wrapper / "request.json")]
    started = time.monotonic()
    try:
        with (wrapper / "execution.log").open("x") as log:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
            )

            def stream_output() -> None:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()

            reader = threading.Thread(target=stream_output, daemon=True)
            reader.start()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                reader.join()
                raise RuntimeError(
                    f"Registered run exceeded its {timeout}-second wall budget; partial artifacts retained"
                ) from None
            reader.join()
            if process.returncode:
                raise RuntimeError(f"Registered action failed; retained execution log: {wrapper}/execution.log")
        return {"status": "completed", "control_dir": str(wrapper), "request": request}
    finally:
        (wrapper / "resource-receipt.json").write_text(
            json.dumps(
                {"function_wall_seconds": time.monotonic() - started, "process_wall_budget_seconds": timeout}, indent=2
            )
            + "\n"
        )
        volume.commit()


@app.function(image=image, cpu=4, memory=16384, timeout=600, retries=0, volumes={"/mnt/halo": volume})
def registered_cpu(request: dict, source_identity: dict) -> dict:
    if request.get("action") not in {"register", "freeze"}:
        raise ValueError("CPU registration function only permits register/freeze")
    return _registered_execute(request, source_identity, 500)


@app.function(
    image=image,
    gpu="H200",
    cpu=(4, 20),
    memory=(131072, 131072),
    timeout=14400,
    retries=0,
    max_containers=1,
    volumes={"/mnt/halo": volume},
)
def registered_compare(request: dict, source_identity: dict) -> dict:
    if request.get("action") != "compare":
        raise ValueError("Registered GPU function only permits compare")
    if request.get("phase") == "final":
        volume.reload()
        path = Path(request["registration"])
        if (
            not path.is_absolute()
            or ".." in path.parts
            or not path.resolve().is_relative_to(Path("/mnt/halo").resolve())
        ):
            raise ValueError("Registration must be on the persistent volume")
        registration = json.loads(path.read_text())
        timeout = int(registration["cost_reservation"]["per_seed_wall_timeout_seconds"])
        if not 600 <= timeout <= 14280:
            raise ValueError("Final job lacks a bounded registered timeout")
    else:
        timeout = 3600
    return _registered_execute(request, source_identity, timeout)


@app.local_entrypoint()
def main(
    dataset_dir: str = "",
    model: str = "mini",
    prepare: bool = False,
    evaluate: bool = False,
    model_run: str = "",
    adapter: bool = False,
    limit: int = 16,
    registered_request: str = "",
) -> None:
    if registered_request:
        request = json.loads(Path(registered_request).read_text())
        worker = registered_compare if request.get("action") == "compare" else registered_cpu
        sys.stdout.write(json.dumps(worker.remote(request, _source_identity()), indent=2) + "\n")
        return
    if prepare:
        sys.stdout.write(json.dumps(prepare_dataset.remote(_source_identity()), indent=2) + "\n")
        return
    if evaluate:
        sys.stdout.write(
            json.dumps(
                development_evaluate.remote(model_run, dataset_dir, _source_identity(), adapter, limit), indent=2
            )
            + "\n"
        )
        return
    if model not in {"mini", "gptoss"}:
        raise ValueError("model must be mini or gptoss")
    path = Path(dataset_dir)
    if not path.is_absolute() or not path.is_relative_to("/mnt/halo") or ".." in path.parts:
        raise ValueError("dataset-dir must be an existing dataset directory on /mnt/halo")
    sys.stdout.write(json.dumps(runtime_gate.remote(model, str(path), _source_identity()), indent=2) + "\n")
