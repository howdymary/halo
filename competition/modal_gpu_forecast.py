"""Validate retained forecast data and run a bounded Halo adaptation on Modal."""

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("halo-gpu-forecast")
repo_root = Path(__file__).resolve().parents[1]
reference_root = repo_root.parent / "compute-forecast-source"
reference_files = (
    "src/compute_forecast/__init__.py",
    "src/compute_forecast/probability_v18.py",
    "src/compute_forecast/market_state_v19.py",
    "configs/market-state-v19.json",
    "configs/ce-continuation-v21.json",
    "results/ce-continuation-v21/data/44134233839/audit.json",
)
image_name = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
image = (
    modal.Image.from_registry(image_name)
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
for reference_file in reference_files:
    image = image.add_local_file(reference_root / reference_file, "/reference/" + reference_file)
volume = modal.Volume.from_name("halo-competition-howdymary", create_if_missing=True, version=2)
retained = modal.Volume.from_name("compute-forecast-data", version=2)
retained_path = (
    "/retained/ce-continuation-v21/inputs/"
    "7d68b74db9ad48fe7ef80dd37fc8878cf3429e0d25d63c40fcfd443e7192b022/dataset.json"
)


def _run(command: list[str], log) -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    if process.wait():
        raise RuntimeError(f"Command failed: {command}; retained log: {log.name}")


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=600,
    volumes={"/mnt/halo": volume, "/retained": retained.with_mount_options(read_only=True)},
)
def prepare() -> dict:
    os.chdir("/workspace")
    root = Path("/mnt/halo")
    for subdir in ("hf/datasets", "tmp", "runs"):
        (root / subdir).mkdir(parents=True, exist_ok=True)
    run_dir = root / "runs" / f"gpu-forecast-{time.time_ns()}"
    run_dir.mkdir()
    dataset_dir = run_dir / "data"
    try:
        with (run_dir / "validation.log").open("w") as log:
            _run(["ruff", "check", "competition"], log)
            _run(
                [
                    "python",
                    "-m",
                    "unittest",
                    "competition.test_gpu_forecast_data",
                    "competition.test_gpu_social_evidence",
                    "competition.trial.test_evidence_json",
                    "-v",
                ],
                log,
            )
            _run(
                [
                    "python",
                    "-m",
                    "competition.gpu_forecast_data",
                    "--dataset",
                    retained_path,
                    "--audit",
                    "/reference/results/ce-continuation-v21/data/44134233839/audit.json",
                    "--reference-repo",
                    "/reference",
                    "--output-dir",
                    str(dataset_dir),
                    "--arm",
                    "price",
                    "--corpus",
                    "same",
                ],
                log,
            )
        manifest = json.loads((dataset_dir / "manifest.json").read_text())
        config = Path("competition/gpu-forecast-smoke.yaml").read_text()
        replacements = {
            "dataset: /mnt/halo/gpu-forecast/train.jsonl": "dataset: " + json.dumps(str(dataset_dir / "train.jsonl")),
            "output_dir: /mnt/halo/checkpoints/gpu-forecast-smoke": "output_dir: "
            + json.dumps(str(run_dir / "checkpoint")),
        }
        for original, replacement in replacements.items():
            if config.count(original) != 1:
                raise ValueError(f"Expected one runtime path in recipe: {original}")
            config = config.replace(original, replacement)
        config_path = run_dir / "smoke.yaml"
        config_path.write_text(config)
        result = {"run_dir": str(run_dir), "config": str(config_path), "manifest": manifest}
        (run_dir / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        volume.commit()


@app.function(image=image, cpu=4, memory=32768, timeout=600, volumes={"/mnt/halo": volume})
def validate(prepared_run: str, social_payload: dict | None = None, manifest_template: str = "") -> dict:
    os.chdir("/workspace")
    run_dir = Path(prepared_run)
    try:
        with (run_dir / "validation-current.log").open("w") as log:
            _run(["ruff", "check", "competition"], log)
            _run(
                [
                    "python",
                    "-m",
                    "unittest",
                    "competition.test_gpu_forecast_data",
                    "competition.test_gpu_social_evidence",
                    "competition.test_evaluate_gpu_forecast",
                    "competition.test_gpu_social_capture",
                    "competition.trial.test_evidence_json",
                    "-v",
                ],
                log,
            )
            if manifest_template:
                template_path = run_dir / "manifest-template.yaml"
                template_path.write_text(manifest_template)
                schema_check = """import sys, yaml
from pathlib import Path
current, template = [yaml.safe_load(Path(p).read_text()) for p in sys.argv[1:]]
def compare(value, expected, path):
    if path == 'extra':
        assert isinstance(value, dict) and all(isinstance(v, str) for v in value.values()), path
    elif isinstance(expected, dict):
        assert isinstance(value, dict) and value.keys() == expected.keys(), path
        for key in expected:
            compare(value[key], expected[key], path + '.' + key if path else key)
    elif expected is None:
        assert value is None or type(value) in (int, float), path
    else:
        assert type(value) is type(expected), path
compare(current, template, '')
assert current['final_review'] is False
print('Manifest keys and types match the official template; final_review is false.')
"""
                _run(["python", "-c", schema_check, "competition/submission.yaml", str(template_path)], log)
            if social_payload is not None:
                input_path = run_dir / "social-input.json"
                input_path.write_text(json.dumps(social_payload, allow_nan=False))
                _run(
                    [
                        "python",
                        "-m",
                        "competition.gpu_social_capture",
                        "--input",
                        str(input_path),
                        "--output-dir",
                        str(run_dir / "social-capture"),
                    ],
                    log,
                )
        return {"log": str(run_dir / "validation-current.log"), "status": "passed"}
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200, volumes={"/mnt/halo": volume})
def smoke(prepared_run: str) -> dict:
    volume.reload()
    os.chdir("/workspace")
    run_dir = Path(prepared_run)
    if run_dir.parent != Path("/mnt/halo/runs") or not run_dir.name.startswith("gpu-forecast-"):
        raise ValueError("Expected a prepared GPU forecasting run directory")
    preparation = json.loads((run_dir / "preparation.json").read_text())
    manifest = preparation["manifest"]
    for name, record in manifest["files"].items():
        raw = (run_dir / "data" / record["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Prepared export changed: {name}")
    subprocess.run(["df", "-h", str(run_dir)], check=True)
    subprocess.run(["free", "-h"], check=True)
    subprocess.run(["nvidia-smi"], check=True)
    if os.statvfs(run_dir).f_bavail * os.statvfs(run_dir).f_frsize < 25 * 1024**3:
        raise RuntimeError("The persistent volume needs at least 25 GiB free.")
    started = time.monotonic()
    losses = []
    history = []
    command = ["python", "scripts/training/sft.py", preparation["config"]]
    try:
        with (run_dir / "training.log").open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
                if (
                    "Could not find response key" in line
                    or "This instance will be ignored in loss calculation" in line
                ):
                    process.terminate()
                    process.wait()
                    raise RuntimeError("Assistant masking failed; refusing this training result.")
                start, end = line.find("{'"), line.rfind("}")
                if start >= 0 and end > start:
                    try:
                        row = ast.literal_eval(line[start : end + 1])
                    except (ValueError, SyntaxError):
                        continue
                    if isinstance(row, dict) and ("loss" in row or "train_runtime" in row):
                        history.append(row)
                        if "loss" in row:
                            loss = float(row["loss"])
                            if not math.isfinite(loss):
                                process.terminate()
                                process.wait()
                                raise RuntimeError("Training reported a nonfinite loss.")
                            losses.append(loss)
            if process.wait():
                raise RuntimeError(f"Halo training failed; see {run_dir / 'training.log'}")
        if len(losses) != 5:
            raise RuntimeError(f"Expected five training losses; found {len(losses)}")
        result = {
            "model": "Qwen/Qwen3.5-4B",
            "hardware": "H100",
            "steps": 5,
            "image": image_name,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "losses": losses,
            "training_history": history,
            "run_dir": str(run_dir),
            "dataset_manifest": manifest,
            "config_sha256": hashlib.sha256(Path(preparation["config"]).read_bytes()).hexdigest(),
            "interpretation": "Five-step engineering check on retained GPU price tasks; no forecast-quality or optimization improvement measured",
        }
        (run_dir / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=900, volumes={"/mnt/halo": volume})
def evaluate(prepared_run: str) -> dict:
    volume.reload()
    os.chdir("/workspace")
    run_dir = Path(prepared_run)
    smoke_result = json.loads((run_dir / "smoke.json").read_text())
    if smoke_result["steps"] != 5 or smoke_result["model"] != "Qwen/Qwen3.5-4B":
        raise ValueError("Evaluation expects the completed five-step forecast adaptation")
    destination = run_dir / "evaluation"
    destination.mkdir()
    adapter = run_dir / "checkpoint/checkpoint-5"
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError("The five-step adapter was not saved")
    try:
        result = {}
        with (destination / "evaluation.log").open("w") as log:
            _run(["nvidia-smi"], log)
            for name in ("base", "smoke-adapter"):
                command = [
                    "python",
                    "-m",
                    "competition.evaluate_gpu_forecast",
                    "--manifest",
                    str(run_dir / "data/manifest.json"),
                    "--predictions",
                    str(destination / (name + ".jsonl")),
                    "--metrics",
                    str(destination / (name + "-metrics.json")),
                ]
                if name == "smoke-adapter":
                    command.extend(["--adapter", str(adapter)])
                _run(command, log)
                result[name] = json.loads((destination / (name + "-metrics.json")).read_text())
        result["interpretation"] = (
            "Single diagnostic comparison on reused development dates after five steps; not a competition quality result or evidence of generalization"
        )
        (destination / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    prepare_only: bool = False,
    prepared_run: str = "",
    validate_only: bool = False,
    evaluate_only: bool = False,
    social_input: str = "",
    manifest_template: str = "",
) -> None:
    if prepare_only and prepared_run:
        raise ValueError("Use prepare-only or prepared-run, not both")
    if validate_only or evaluate_only:
        if not prepared_run or prepare_only:
            raise ValueError("Validation and evaluation need an existing prepared-run")
        if validate_only and evaluate_only:
            raise ValueError("Select validation or evaluation")
        if validate_only:
            social_payload = json.loads(Path(social_input).read_text()) if social_input else None
            template = Path(manifest_template).read_text() if manifest_template else ""
            result = validate.remote(prepared_run, social_payload, template)
        else:
            result = evaluate.remote(prepared_run)
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        return
    preparation = {"run_dir": prepared_run} if prepared_run else prepare.remote()
    result = preparation if prepare_only else smoke.remote(preparation["run_dir"])
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
