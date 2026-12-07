"""Register, develop, freeze, then execute fresh matched base/SFT pairs.

All commands run inside the official Halo image. Final-test files are opened
only after the frozen registration, source and prerequisite gates validate.
"""

import argparse
import hashlib
import json
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from competition.gpu_grounding_eval import evaluate_predictions
from competition.gpu_grounding_native_eval import generate_rows
from competition.gpu_grounding_native_protocol import within_persistent_root
from competition.gpu_grounding_regression import fixture_sha256, score_regression, write_regression
from competition.gpu_grounding_runtime import _audit

SEEDS = (17, 29, 43)
SCHEMA = "gpu-grounding-registration-v1"
COMPETITION = Path(__file__).resolve().parent
POLICY = {
    "gpu": "H200",
    "gpu_count": 1,
    "cpu": 4,
    "cpu_limit": 20,
    "memory_gib": 128,
    "memory_limit_gib": 128,
    "published_resource_rate_upper_bound_usd_hour": 6.955776,
    "resource_rate_scope": "Default preemptible H200, no region markup; invoice pending.",
    "max_prompt_tokens": 4096,
    "max_generated_tokens_including_reasoning": 2048,
    "per_request_max_seconds": 120,
    "do_sample": False,
    "mini_reasoning_effort": "none",
    "gptoss": "SFT empty-analysis/final prefill",
    "all_missing_invalid_truncated_fail": True,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def retained_predictions(path: Path) -> tuple[list[dict], list[int]]:
    rows, malformed = [], []
    if path.exists():
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A killed write has no trustworthy ID; retain the raw file,
                # disclose its line and let the expected ID score as missing.
                malformed.append(number)
    return rows, malformed


def source_hashes() -> dict:
    return {path.name: sha(path) for path in sorted(COMPETITION.glob("gpu_grounding*.py"))}


def full_source_sha256() -> str:
    root = COMPETITION.parent
    files = [
        item for name in ("halo", "scripts", "jinja-templates") for item in (root / name).rglob("*") if item.is_file()
    ]
    files.extend(
        item
        for pattern in ("gpu_grounding*", "test_gpu_grounding*")
        for item in COMPETITION.glob(pattern)
        if item.suffix in {".py", ".yaml"}
    )
    digest = hashlib.sha256()
    for item in sorted(files):
        if "__pycache__" not in item.parts and item.suffix != ".pyc":
            digest.update(str(item.relative_to(root)).encode() + b"\0" + item.read_bytes() + b"\0")
    return digest.hexdigest()


def checked_path(value: str | Path) -> Path:
    path = Path(value)
    if not within_persistent_root(path, Path("/mnt/halo")):
        raise ValueError("Registered inputs/outputs must stay on the persistent volume")
    return path


def load_registration(path: Path, expected: str) -> dict:
    checked_path(path)
    if sha(path) != expected:
        raise ValueError("Registration hash differs from the explicit requested hash")
    registration = json.loads(path.read_text())
    if (
        registration["schema_version"] != SCHEMA
        or registration["source_hashes"] != source_hashes()
        or registration["full_source_sha256"] != full_source_sha256()
    ):
        raise ValueError("Registration schema or bound source changed; preserve old attempts and register new work")
    dataset = checked_path(registration["dataset_dir"])
    if sha(dataset / "manifest.json") != registration["dataset_sha256"]:
        raise ValueError("The bound dataset manifest changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if fixture_sha256() != registration["regression_fixture_sha256"]:
        raise ValueError("Frozen generic diagnostic changed")
    diagnostic_manifest = path.parent / "regression/manifest.json"
    if sha(diagnostic_manifest) != registration["regression_manifest_sha256"]:
        raise ValueError("Generic diagnostic export manifest changed")
    if any(
        sha(diagnostic_manifest.parent / name) != digest
        for name, digest in json.loads(diagnostic_manifest.read_text())["files"].items()
    ):
        raise ValueError("Generic diagnostic prompts or key changed")
    for record in registration["candidates"].values():
        if sha(path.parent / record["path"]) != record["sha256"]:
            raise ValueError("Registered training recipe changed")
    if registration["status"] == "frozen":
        required = {
            "coverage_gate_path",
            "cost_reservation_path",
            "development_file_hashes",
            "development_attempt_dir",
            "selected_candidate",
        }
        if not required.issubset(registration):
            raise ValueError("Final registration lacks mandatory frozen pretest bindings")
        for key in ("coverage_gate", "cost_reservation"):
            if sha(checked_path(registration[key + "_path"])) != registration[key + "_sha256"]:
                raise ValueError("A mandatory pretest gate changed after freeze")
        for name, digest in registration["development_file_hashes"].items():
            if sha(Path(registration["development_attempt_dir"]) / name) != digest:
                raise ValueError("Development selection evidence changed after freeze")
        if registration["selected_candidate"] not in registration["candidates"]:
            raise ValueError("Frozen registration selects an unregistered recipe")
    # Development binds the manifest's precomputed final hashes without opening
    # final files. Only a fully validated frozen registration can hash them.
    for name, digest in manifest["files"].items():
        if name.startswith("test.") and registration["status"] != "frozen":
            continue
        if sha(dataset / name) != digest:
            raise ValueError("An immutable dataset export changed")
    return registration


def register(request: dict) -> dict:
    dataset = checked_path(request["dataset_dir"])
    model_run = checked_path(request["model_run"])
    output = checked_path(request["output_dir"])
    if output.exists():
        raise ValueError("Registration directory must be fresh")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["seed"] != 17 or manifest["schema_version"] != "gpu-grounding-controlled-v2":
        raise ValueError("Require the fixed reviewed v2 dataset export at dataset seed17")
    if manifest["native_reasoning_effort"] != "none" or manifest["inference_files_contain_gold"]:
        raise ValueError("Missing compact metadata or prompt/gold separation")
    resolved = yaml.safe_load((model_run / "resolved.yaml").read_text())
    budget = float(request.get("budget_usd", 100))
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Registration budget must be finite and positive")
    family = "mini" if resolved["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini" else "gptoss"
    if resolved["model_name_or_path"] not in {"thinkingmachines/Inkling-2-Mini", "openai/gpt-oss-20b"}:
        raise ValueError("Unsupported native family")
    output.mkdir(parents=True)
    candidates = {}
    for name in ("a", "b"):
        recipe = yaml.safe_load((COMPETITION / f"gpu_grounding_{family}_candidate_{name}.yaml").read_text())
        recipe["model_revision"] = resolved["model_revision"]
        destination = output / f"candidate-{name}.yaml"
        destination.write_text(yaml.safe_dump(recipe, sort_keys=False))
        candidates[name] = {"path": destination.name, "sha256": sha(destination)}
    write_regression(output / "regression")
    rendering = {
        "model_revision": resolved["model_revision"],
        "chat_template_sha256": json.loads((model_run / "mask-audit.json").read_text())["template_sha256"],
        "mini_reasoning_effort": "none" if family == "mini" else None,
        "assistant_message_template": recipe["assistant_message_template"],
        "gptoss_final_prefill": family == "gptoss",
    }
    policy_hash = canonical_sha(
        {
            "policy": POLICY,
            "rendering": rendering,
            "parser": sha(COMPETITION / "gpu_grounding_native_protocol.py"),
            "native_loader": sha(COMPETITION / "gpu_grounding_native_model.py"),
            "generator": sha(COMPETITION / "gpu_grounding_native_eval.py"),
        }
    )
    registration = {
        "schema_version": SCHEMA,
        "status": "development",
        "dataset_dir": str(dataset),
        "dataset_sha256": sha(dataset / "manifest.json"),
        "case_set_sha256": manifest["case_set_sha256"],
        "dataset_seed": 17,
        "optimizer_seeds": list(SEEDS),
        "family": family,
        "model": resolved["model_name_or_path"],
        "model_revision": resolved["model_revision"],
        "source_hashes": source_hashes(),
        "full_source_sha256": full_source_sha256(),
        "candidates": candidates,
        "regression_fixture_sha256": fixture_sha256(),
        "regression_manifest_sha256": sha(output / "regression/manifest.json"),
        "rendering": rendering,
        "rendering_sha256": canonical_sha(rendering),
        "evaluation_policy": POLICY,
        "evaluation_policy_sha256": policy_hash,
        "budget_usd": budget,
        "selection": {
            "max_candidates": 2,
            "seed": 17,
            "full_development_presentations": 240,
            "criterion": "highest_sft_family_macro_success_then_candidate_name",
            "maximum_base_success": 0.95,
            "minimum_dev_gain": 0.02,
            "maximum_generic_accuracy_drop": 0.05,
        },
        "retry_policy": "One attempt per candidate/screen size; fresh final pairs once per seed; retain failures.",
    }
    write_json(output / "registration.json", registration)
    write_json(
        output / "coverage-gate.template.json",
        {
            "dataset_sha256": registration["dataset_sha256"],
            "independent_semantic_review_passed": False,
            "all_required_strata_reviewed": False,
            "unresolved_ambiguities": None,
            "semantic_review_report_path": "",
            "semantic_review_report_sha256": "",
        },
    )
    write_json(
        output / "cost-reservation.template.json",
        {
            "per_seed_wall_timeout_seconds": 7200,
            "verified_compute_rate_upper_bound_usd_hour": 7.0,
            "storage_reservation_usd": 2.0,
            "available_project_usd": budget,
            "development_cost_upper_bound_usd": None,
            "development_cost_evidence_reviewed": False,
            "development_wall_seconds": None,
            "development_startup_idle_margin_seconds": None,
            "invoice_cost_usd": None,
            "billing_rate_snapshot_path": "",
            "billing_rate_snapshot_sha256": "",
        },
    )
    return {"registration": str(output / "registration.json"), "sha256": sha(output / "registration.json")}


def command(args: list[str], log: Path) -> float:
    started = time.monotonic()
    with log.open("x") as stream:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        if process.wait():
            raise RuntimeError(f"Stage failed; retained log: {log}")
    return time.monotonic() - started


def final_pairs_manifest(path: Path, registration: dict, registration_hash: str) -> None:
    pairs = []
    for seed in SEEDS:
        attempt = path.parent / "attempts" / f"final-{registration['selected_candidate']}-480-seed{seed}"
        if not (attempt / "outcome.json").exists():
            return
        pair = {"seed": seed}
        for role in ("base", "sft"):
            report = attempt / (role + "-study/metrics.json")
            pair[role + "_report"] = {"path": str(report.relative_to(path.parent)), "sha256": sha(report)}
        pairs.append(pair)
    destination = path.parent / "pairs-final.json"
    if destination.exists():
        raise ValueError("The final pair manifest already exists; preserve it without rewriting")
    write_json(
        destination,
        {
            "schema_version": "gpu-grounding-comparison-pairs-v1",
            "mode": "confirmatory",
            "dataset_sha256": registration["dataset_sha256"],
            "protocol_sha256": registration_hash,
            "evaluation_policy_sha256": registration["evaluation_policy_sha256"],
            "pairs": pairs,
            "bootstrap": {"draws": 10000, "seed": 20261207},
        },
    )


def _score(registration: dict, registration_hash: str, attempt: Path, role: str, phase: str, seed: int) -> dict:
    split = "test" if phase == "final" else "development"
    study = attempt / (role + "-study")
    study.mkdir(exist_ok=True)
    predictions, malformed = retained_predictions(study / "predictions.jsonl")
    metrics = evaluate_predictions(
        jsonl(Path(registration["dataset_dir"]) / f"{split}.gold.jsonl"),
        predictions,
    )
    metrics["malformed_prediction_line_numbers"] = malformed
    metrics["run_identity"] = {
        "dataset_sha256": registration["dataset_sha256"],
        "protocol_sha256": registration_hash,
        "evaluation_policy_sha256": registration["evaluation_policy_sha256"],
        "seed": seed,
        "phase": phase,
        "role": role,
    }
    write_json(study / "metrics.json", metrics)
    diagnostic = attempt / (role + "-regression")
    diagnostic.mkdir(exist_ok=True)
    key = json.loads((Path(registration["registration_dir"]) / "regression/regression.gold.json").read_text())
    predictions, malformed = retained_predictions(diagnostic / "predictions.jsonl")
    report = score_regression(key, predictions)
    report["malformed_prediction_line_numbers"] = malformed
    write_json(diagnostic / "metrics.json", report)
    return {"study": str(study / "metrics.json"), "regression": str(diagnostic / "metrics.json")}


def compare(request: dict) -> dict:
    path = checked_path(request["registration"])
    registration_hash = request["registration_sha256"]
    registration = load_registration(path, registration_hash)
    registration["registration_dir"] = str(path.parent)
    phase, seed = request["phase"], int(request.get("seed", 17))
    if phase not in {"development", "final"}:
        raise ValueError("Phase must be development or final")
    if phase == "final":
        if registration["status"] != "frozen" or seed not in SEEDS:
            raise ValueError("Final test requires the frozen registration and seed17/29/43")
        candidate, limit = registration["selected_candidate"], 480
    else:
        if (
            registration["status"] != "development"
            or seed != 17
            or (path.parent / "frozen-registration.json").exists()
        ):
            raise ValueError("Development search is seed17 only and cannot continue after freeze")
        candidate, limit = request["candidate"], int(request.get("limit", 240))
        if candidate not in registration["candidates"] or limit not in {16, 240}:
            raise ValueError("Only registered candidateA/B and screen16/full240 are allowed")
    attempt = path.parent / "attempts" / f"{phase}-{candidate}-{limit}-seed{seed}"
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(
        attempt / "claim.json",
        {**request, "registration_sha256": registration_hash, "seed": seed, "candidate": candidate},
    )
    recipe = yaml.safe_load((path.parent / registration["candidates"][candidate]["path"]).read_text())
    recipe.update(
        dataset=str(Path(registration["dataset_dir"]) / "train.jsonl"),
        seed=seed,
        data_seed=seed,
        output_dir=str(attempt / "adapter"),
    )
    (attempt / "resolved.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    outcome = {
        "status": "failed",
        "phase": phase,
        "seed": seed,
        "candidate": candidate,
        "limit": limit,
        "attempt_dir": str(attempt),
    }
    started = time.monotonic()
    try:
        internal = [sys.executable, "-m", "competition.gpu_grounding_registered_run", "--internal", str(attempt)]
        command(internal + ["--stage", "audit"], attempt / "audit.log")
        for role in ("base", "sft"):
            if role == "sft":
                outcome["sft_seconds"] = command(
                    [sys.executable, "scripts/training/sft.py", str(attempt / "resolved.yaml")], attempt / "sft.log"
                )
                checkpoints = sorted((attempt / "adapter").glob("checkpoint-*"))
                if len(checkpoints) != 1 or not (checkpoints[0] / "adapter_model.safetensors").is_file():
                    raise RuntimeError("Expected one complete native adapter checkpoint")
                state = json.loads((checkpoints[0] / "trainer_state.json").read_text())
                if state["global_step"] < 1 or state["global_step"] != state["max_steps"]:
                    raise RuntimeError("Native SFT did not complete the registered single-pass schedule")
                write_json(
                    attempt / "adapter.json",
                    {"path": str(checkpoints[0]), "sha256": sha(checkpoints[0] / "adapter_model.safetensors")},
                )
            for scope in ("study", "regression"):
                command(internal + ["--stage", role + "-" + scope], attempt / (role + "-" + scope + ".log"))
            outcome[role] = _score(registration, registration_hash, attempt, role, phase, seed)
        outcome["status"] = "completed"
        return outcome
    finally:
        for role in ("base", "sft"):
            if role not in outcome:
                outcome[role] = _score(registration, registration_hash, attempt, role, phase, seed)
        outcome["wall_seconds"] = time.monotonic() - started
        write_json(attempt / "outcome.json", outcome)
        if phase == "final":
            final_pairs_manifest(path, registration, registration_hash)


def internal(attempt: Path, stage: str) -> dict:
    claim = json.loads((attempt / "claim.json").read_text())
    registration = load_registration(Path(claim["registration"]), claim["registration_sha256"])
    if claim["phase"] == "final" and registration["status"] != "frozen":
        raise ValueError("Final-test access is locked until the registration is frozen")
    expected_limit = 480 if claim["phase"] == "final" else int(claim.get("limit", 240))
    expected_attempt = (
        Path(claim["registration"]).parent
        / "attempts"
        / f"{claim['phase']}-{claim['candidate']}-{expected_limit}-seed{claim['seed']}"
    )
    if attempt.resolve() != expected_attempt.resolve() or claim["seed"] not in (
        SEEDS if claim["phase"] == "final" else (17,)
    ):
        raise ValueError("Internal stage does not belong to the claimed registered seed attempt")
    if claim["phase"] == "final" and claim["candidate"] != registration["selected_candidate"]:
        raise ValueError("Final stage requests an unselected recipe")
    config = yaml.safe_load((attempt / "resolved.yaml").read_text())
    candidate = claim["candidate"]
    expected = yaml.safe_load(
        (Path(claim["registration"]).parent / registration["candidates"][candidate]["path"]).read_text()
    )
    expected.update(
        dataset=str(Path(registration["dataset_dir"]) / "train.jsonl"),
        seed=claim["seed"],
        data_seed=claim["seed"],
        output_dir=str(attempt / "adapter"),
    )
    if config != expected:
        raise ValueError("Resolved recipe differs from the registered recipe and declared runtime overrides")
    if stage == "audit":
        return _audit(config, jsonl(Path(registration["dataset_dir"]) / "train.jsonl"), attempt)

    role, scope = stage.split("-", 1)
    if role not in {"base", "sft"} or scope not in {"study", "regression"}:
        raise ValueError("Unknown registered generation stage")
    if scope == "study":
        split = "test" if claim["phase"] == "final" else "development"
        source = Path(registration["dataset_dir"]) / f"{split}.prompts.jsonl"
        rows = jsonl(source)[: 480 if claim["phase"] == "final" else int(claim.get("limit", 240))]
    else:
        source = Path(claim["registration"]).parent / "regression/regression.prompts.jsonl"
        rows = jsonl(source)
        split = "regression"
    adapter = Path(json.loads((attempt / "adapter.json").read_text())["path"]) if role == "sft" else None
    return generate_rows(
        config,
        rows,
        attempt / stage,
        adapter,
        split,
        sha(source),
        stage_wall_seconds=3150,
        expected_template_sha256=registration["rendering"]["chat_template_sha256"],
    )


def freeze(request: dict) -> dict:
    path = checked_path(request["registration"])
    registration = load_registration(path, request["registration_sha256"])
    if registration["status"] != "development":
        raise ValueError("Only a development registration can freeze")
    eligible = []
    for name in registration["candidates"]:
        attempt = path.parent / "attempts" / f"development-{name}-240-seed17"
        if not (attempt / "outcome.json").exists():
            continue
        outcome = json.loads((attempt / "outcome.json").read_text())
        if outcome["status"] != "completed":
            continue
        reports = [json.loads((attempt / (role + "-study/metrics.json")).read_text()) for role in ("base", "sft")]
        if any(report["missing_predictions"] or report["expected_presentations"] != 240 for report in reports):
            continue
        eligible.append((reports[1]["family_macro_success"], name, attempt, reports, outcome))
    if not eligible:
        raise ValueError("Complete full240 development paired runs before selecting a recipe")
    _, selected, attempt, reports, outcome = sorted(eligible, key=lambda row: (-row[0], row[1]))[0]
    base, trained = [report["family_macro_success"] for report in reports]
    diagnostic = [
        json.loads((attempt / (role + "-regression/metrics.json")).read_text())["accuracy"] for role in ("base", "sft")
    ]
    thresholds = registration["selection"]
    if base >= thresholds["maximum_base_success"] or trained - base < thresholds["minimum_dev_gain"]:
        raise ValueError("Mandatory development headroom/gain gate failed")
    if diagnostic[0] - diagnostic[1] > thresholds["maximum_generic_accuracy_drop"]:
        raise ValueError("Generic regression diagnostic exceeded its registered drop allowance")
    coverage_path, cost_path = checked_path(request["coverage_gate"]), checked_path(request["cost_reservation"])
    coverage, costs = [json.loads(item.read_text()) for item in (coverage_path, cost_path)]
    if (
        coverage.get("dataset_sha256") != registration["dataset_sha256"]
        or coverage.get("independent_semantic_review_passed") is not True
    ):
        raise ValueError("Mandatory independent pretest coverage/oracle review is not complete")
    if coverage.get("unresolved_ambiguities") != 0 or coverage.get("all_required_strata_reviewed") is not True:
        raise ValueError("Pretest coverage review has unresolved ambiguity or missing strata")
    review_path = checked_path(coverage["semantic_review_report_path"])
    if sha(review_path) != coverage["semantic_review_report_sha256"]:
        raise ValueError("Independent review report hash does not match")
    seconds = int(costs["per_seed_wall_timeout_seconds"])
    rate = float(costs["verified_compute_rate_upper_bound_usd_hour"])
    storage = float(costs["storage_reservation_usd"])
    available, development_cost = (
        float(costs["available_project_usd"]),
        float(costs["development_cost_upper_bound_usd"]),
    )
    development_wall = float(costs["development_wall_seconds"])
    development_margin = float(costs["development_startup_idle_margin_seconds"])
    if (
        not all(
            math.isfinite(value)
            for value in (rate, storage, available, development_cost, development_wall, development_margin)
        )
        or not 600 <= seconds <= 14280
        or rate < 7
        or storage < 0
        or development_cost < 0
        or development_wall < 0
        or development_margin < 0
    ):
        raise ValueError("Invalid bounded H200 cost reservation")
    recorded_attempts = [
        json.loads(item.read_text()) for item in sorted((path.parent / "attempts").glob("development-*/outcome.json"))
    ]
    recorded_wall = sum(item["wall_seconds"] for item in recorded_attempts)
    if development_wall < recorded_wall or development_margin < 60 * len(recorded_attempts):
        raise ValueError("Development cost evidence must cover recorded wall time plus startup/idle margin")
    if development_cost < (development_wall + development_margin) * rate / 3600:
        raise ValueError("Development cost upper bound does not cover its wall-time evidence")
    study_seconds = sum(
        json.loads((attempt / (role + "-study/summary.json")).read_text())["wall_seconds_including_load"]
        for role in ("base", "sft")
    )
    diagnostic_seconds = sum(
        json.loads((attempt / (role + "-regression/summary.json")).read_text())["wall_seconds_including_load"]
        for role in ("base", "sft")
    )
    predicted = math.ceil(1.5 * (2 * study_seconds + diagnostic_seconds + outcome["sft_seconds"]))
    required = 3 * (seconds + 120) * rate / 3600 + storage
    if seconds < predicted or required > available or required + development_cost > registration["budget_usd"]:
        raise ValueError("Measured full-cohort duration or three-seed cost reservation does not fit")
    snapshot = checked_path(costs["billing_rate_snapshot_path"])
    if (
        sha(snapshot) != costs["billing_rate_snapshot_sha256"]
        or costs.get("development_cost_evidence_reviewed") is not True
    ):
        raise ValueError("Review measured development wall time and verified rate evidence before final reservation")
    frozen = {
        **registration,
        "status": "frozen",
        "selected_candidate": selected,
        "development_outcome_sha256": sha(attempt / "outcome.json"),
        "coverage_gate": coverage,
        "coverage_gate_path": str(coverage_path),
        "coverage_gate_sha256": sha(coverage_path),
        "cost_reservation": costs,
        "cost_reservation_path": str(cost_path),
        "cost_reservation_sha256": sha(cost_path),
        "predicted_per_seed_seconds_with_50pct_margin": predicted,
        "three_seed_reserved_usd": required,
        "development_attempt_dir": str(attempt),
        "development_file_hashes": {
            str(item.relative_to(attempt)): sha(item) for item in sorted(attempt.rglob("*")) if item.is_file()
        },
        "invoice_cost_usd": None,
    }
    destination = path.parent / "frozen-registration.json"
    if destination.exists():
        raise ValueError("The final registration was already frozen")
    write_json(destination, frozen)
    return {
        "registration": str(destination),
        "sha256": sha(destination),
        "selected_candidate": selected,
        "reserved_usd": required,
    }


def dispatch(request: dict) -> dict:
    handlers = {"register": register, "compare": compare, "freeze": freeze}
    if request.get("action") not in handlers:
        raise ValueError("Action must be register, compare or freeze")
    return handlers[request["action"]](request)


def main() -> None:
    def wall_timeout(_signum, _frame):
        raise TimeoutError("Registered wall budget expired; remaining outputs count as failures")

    signal.signal(signal.SIGTERM, wall_timeout)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--internal", type=Path)
    parser.add_argument("--stage")
    args = parser.parse_args()
    if args.internal:
        result = internal(checked_path(args.internal), args.stage)
    elif args.request:
        result = dispatch(json.loads(checked_path(args.request).read_text()))
    else:
        parser.error("Pass one request file or an internal stage")
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
