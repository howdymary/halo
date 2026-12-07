"""Registered work binds evidence before final access and preserves failed attempts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from competition import gpu_grounding_registered_run as run
from competition.gpu_grounding_data import write_dataset


class RegisteredRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # Persistence boundary itself is tested with real symlinks separately;
        # these CPU fixtures use temporary paths rather than a paid Modal volume.
        self.boundary = patch.object(run, "checked_path", side_effect=Path)
        self.boundary.start()
        self.addCleanup(self.boundary.stop)
        self.dataset = self.root / "data"
        write_dataset(self.dataset, seed=17)
        model = self.root / "runtime"
        model.mkdir()
        (model / "resolved.yaml").write_text(
            yaml.safe_dump(
                {
                    "model_name_or_path": "openai/gpt-oss-20b",
                    "model_revision": "a" * 40,
                }
            )
        )
        run.write_json(model / "mask-audit.json", {"template_sha256": "b" * 64})
        result = run.register(
            {
                "dataset_dir": str(self.dataset),
                "model_run": str(model),
                "output_dir": str(self.root / "registered"),
                "budget_usd": 100,
            }
        )
        self.path, self.digest = Path(result["registration"]), result["sha256"]
        self.registration = json.loads(self.path.read_text())

    def test_development_registration_cannot_open_final_examples(self):
        with (
            patch.object(run, "jsonl", side_effect=AssertionError("Final examples opened")),
            self.assertRaisesRegex(ValueError, "frozen registration"),
        ):
            run.compare(
                {"registration": str(self.path), "registration_sha256": self.digest, "phase": "final", "seed": 17}
            )

    def test_recipe_tampering_invalidates_registration(self):
        recipe = self.path.parent / "candidate-a.yaml"
        changed = yaml.safe_load(recipe.read_text())
        changed["learning_rate"] = 0.9
        recipe.write_text(yaml.safe_dump(changed))
        with self.assertRaisesRegex(ValueError, "recipe changed"):
            run.load_registration(self.path, self.digest)

    def test_development_does_not_even_hash_final_files(self):
        actual_sha = run.sha

        def blinded_sha(path):
            if path.name.startswith("test."):
                raise AssertionError("Final file opened before freeze")
            return actual_sha(path)

        with patch.object(run, "sha", side_effect=blinded_sha):
            run.load_registration(self.path, self.digest)

    def test_partial_prediction_write_is_disclosed_without_rescuing_an_answer(self):
        path = self.root / "partial.jsonl"
        path.write_text('{"presentation_id":"p","response":"{}"}\n{"presentation_id":')
        rows, malformed = run.retained_predictions(path)
        self.assertEqual([row["presentation_id"] for row in rows], ["p"])
        self.assertEqual(malformed, [2])

    def test_failed_attempt_counts_missing_outputs_and_cannot_retry(self):
        request = {
            "registration": str(self.path),
            "registration_sha256": self.digest,
            "phase": "development",
            "candidate": "a",
            "seed": 17,
            "limit": 16,
        }
        with patch.object(run, "command", side_effect=RuntimeError("simulated runtime failure")):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                run.compare(request)
            with self.assertRaises(FileExistsError):
                run.compare(request)
        attempt = self.path.parent / "attempts/development-a-16-seed17"
        study = json.loads((attempt / "sft-study/metrics.json").read_text())
        diagnostic = json.loads((attempt / "sft-regression/metrics.json").read_text())
        self.assertEqual(study["expected_presentations"], 240)
        self.assertEqual(study["missing_predictions"], 240)
        self.assertTrue(all(not row["success"] for row in study["rows"]))
        self.assertEqual(diagnostic["accuracy"], 0)

    def _freeze_request(self, base=0.4, trained=0.6):
        attempt = self.path.parent / "attempts/development-a-240-seed17"
        attempt.mkdir(parents=True)
        run.write_json(attempt / "outcome.json", {"status": "completed", "sft_seconds": 30, "wall_seconds": 270})
        (attempt / "resolved.yaml").write_text("owned_cpu_fixture: true\n")
        for role, success in (("base", base), ("sft", trained)):
            study, regression = attempt / (role + "-study"), attempt / (role + "-regression")
            study.mkdir()
            regression.mkdir()
            run.write_json(
                study / "metrics.json",
                {"missing_predictions": 0, "expected_presentations": 240, "family_macro_success": success},
            )
            run.write_json(study / "summary.json", {"wall_seconds_including_load": 60})
            (study / "predictions.jsonl").write_text('{"owned_cpu_fixture":true}\n')
            run.write_json(regression / "metrics.json", {"accuracy": 1.0})
            run.write_json(regression / "summary.json", {"wall_seconds_including_load": 60})
        review, billing = self.root / "review.txt", self.root / "billing.txt"
        review.write_text("Owned CPU fixture: independent pretest semantic review completed.")
        billing.write_text("Owned CPU fixture: verified H200 resource rate upper bound.")
        coverage, costs = self.root / "coverage.json", self.root / "costs.json"
        run.write_json(
            coverage,
            {
                "dataset_sha256": self.registration["dataset_sha256"],
                "independent_semantic_review_passed": True,
                "all_required_strata_reviewed": True,
                "unresolved_ambiguities": 0,
                "semantic_review_report_path": str(review),
                "semantic_review_report_sha256": run.sha(review),
            },
        )
        run.write_json(
            costs,
            {
                "per_seed_wall_timeout_seconds": 600,
                "verified_compute_rate_upper_bound_usd_hour": 7,
                "storage_reservation_usd": 2,
                "available_project_usd": 100,
                "development_cost_upper_bound_usd": 1,
                "development_cost_evidence_reviewed": True,
                "development_wall_seconds": 270,
                "development_startup_idle_margin_seconds": 60,
                "invoice_cost_usd": None,
                "billing_rate_snapshot_path": str(billing),
                "billing_rate_snapshot_sha256": run.sha(billing),
            },
        )
        return {
            "registration": str(self.path),
            "registration_sha256": self.digest,
            "coverage_gate": str(coverage),
            "cost_reservation": str(costs),
        }

    def test_freeze_requires_headroom_and_binds_coverage_evidence(self):
        frozen = run.freeze(self._freeze_request())
        self.assertEqual(run.load_registration(Path(frozen["registration"]), frozen["sha256"])["status"], "frozen")
        coverage = self.root / "coverage.json"
        coverage.write_text(coverage.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "pretest gate changed"):
            run.load_registration(Path(frozen["registration"]), frozen["sha256"])

    def test_ceiling_baseline_prevents_final_freeze(self):
        with self.assertRaisesRegex(ValueError, "headroom/gain"):
            run.freeze(self._freeze_request(base=0.97, trained=0.99))

    def test_freeze_binds_raw_predictions_and_actual_resolved_recipe(self):
        frozen = run.freeze(self._freeze_request())
        registration = json.loads(Path(frozen["registration"]).read_text())
        self.assertIn("base-study/predictions.jsonl", registration["development_file_hashes"])
        self.assertIn("resolved.yaml", registration["development_file_hashes"])
        predictions = Path(registration["development_attempt_dir"]) / "base-study/predictions.jsonl"
        predictions.write_text(predictions.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "selection evidence changed"):
            run.load_registration(Path(frozen["registration"]), frozen["sha256"])

    def test_cost_bound_cannot_ignore_measured_development_time(self):
        request = self._freeze_request()
        cost_path = Path(request["cost_reservation"])
        costs = json.loads(cost_path.read_text())
        costs["development_cost_upper_bound_usd"] = 0.01
        run.write_json(cost_path, costs)
        with self.assertRaisesRegex(ValueError, "does not cover its wall-time"):
            run.freeze(request)


if __name__ == "__main__":
    unittest.main()
