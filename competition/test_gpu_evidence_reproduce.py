"""Public reproduction control-plane checks; never open final fixtures or generate responses."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition import gpu_evidence_reproduce as reproduce
from competition import gpu_evidence_reproduce_worker as worker


class PublicReproductionTests(unittest.TestCase):
    def test_main_and_secondary_geometry_and_time_allowances_are_frozen(self):
        self.assertEqual(worker.dataset_contract({}), ("test", 480, 3150))
        transfer = {
            "expected_split": "transfer",
            "expected_rows": 240,
            "prompt_filename": "transfer.prompts.jsonl",
            "stage_wall_seconds": 1500,
        }
        self.assertEqual(worker.dataset_contract(transfer), ("transfer", 240, 1500))
        for changes in (
            {"expected_rows": 16},
            {"prompt_filename": "development.prompts.jsonl"},
            {"stage_wall_seconds": 3150},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                worker.dataset_contract({**transfer, **changes})

    def test_resource_guards_refuse_each_shortfall_and_other_hardware(self):
        healthy = {
            "cache_free_bytes": 80 * worker.GIB,
            "effective_available_ram_bytes": 100 * worker.GIB,
            "cuda_available": True,
            "cuda_device_count": 1,
            "cuda_device_name": "NVIDIA H200",
            "cuda_free_bytes": 130 * worker.GIB,
            "nvidia_smi_returncode": 0,
            "nvidia_smi_gpu_rows": 1,
            "uncorrected_volatile_ecc_errors": 0,
        }
        self.assertEqual(worker.preflight_problems(healthy), [])
        for changes in (
            {"cache_free_bytes": 49 * worker.GIB},
            {"effective_available_ram_bytes": 63 * worker.GIB},
            {"cuda_free_bytes": 54 * worker.GIB},
            {"cuda_device_count": 2},
            {"cuda_available": False},
            {"cuda_device_name": "NVIDIA H100"},
            {"nvidia_smi_returncode": 1},
            {"uncorrected_volatile_ecc_errors": 1},
            {"uncorrected_volatile_ecc_errors": None},
        ):
            with self.subTest(changes=changes):
                self.assertTrue(worker.preflight_problems({**healthy, **changes}))

    def test_cuda_uuid_query_matches_assigned_device_for_bare_gpu_and_mig_forms(self):
        bare = "0307fbef-eb19-f91d-d585-603cc6703c32"
        original_read = Path.read_text

        def read(path, *args, **kwargs):
            if str(path) == "/proc/meminfo":
                return "MemAvailable: 134217728 kB\n"
            if str(path) == "/sys/fs/cgroup/memory.max":
                return "max\n"
            return original_read(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, raw in enumerate((bare, "GPU-" + bare, "MIG-" + bare)):
                expected = "GPU-" + bare if index == 0 else raw
                with self.subTest(raw=raw):
                    with (
                        patch.object(Path, "read_text", read),
                        patch.object(
                            worker.shutil,
                            "disk_usage",
                            return_value=SimpleNamespace(total=500 * worker.GIB, free=80 * worker.GIB),
                        ),
                        patch.object(worker.torch.cuda, "is_available", return_value=True),
                        patch.object(worker.torch.cuda, "device_count", return_value=1),
                        patch.object(worker.torch.cuda, "get_device_name", return_value="NVIDIA H200"),
                        patch.object(
                            worker.torch.cuda, "mem_get_info", return_value=(130 * worker.GIB, 141 * worker.GIB)
                        ),
                        patch.object(
                            worker.torch.cuda, "get_device_properties", return_value=SimpleNamespace(uuid=raw)
                        ),
                        patch.object(
                            worker.subprocess,
                            "run",
                            return_value=SimpleNamespace(returncode=0, stdout="NVIDIA H200, 141000, 130000, 35, 0\n"),
                        ) as query,
                    ):
                        path = worker.saved_resource_preflight(root / "cache", root / ("result" + str(index)))
                    facts = json.loads(path.read_text())
                    self.assertEqual(facts["status"], "passed")
                    self.assertEqual(facts["cuda_device_uuid"], raw)
                    self.assertEqual(facts["nvidia_smi_query_device_id"], expected)
                    self.assertIn("--id=" + expected, query.call_args.args[0])

    def test_failed_preflight_is_saved_and_prevents_any_snapshot_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = root / "request.json"
            request.write_text(
                json.dumps(
                    {"config": str(root / "config.yaml"), "output": str(root / "result"), "cache": str(root / "cache")}
                )
            )
            (root / "config.yaml").write_text("model_name_or_path: openai/gpt-oss-20b\n")
            with (
                patch.object(
                    worker.shutil,
                    "disk_usage",
                    return_value=SimpleNamespace(total=100 * worker.GIB, free=1 * worker.GIB),
                ),
                patch.object(worker.torch.cuda, "is_available", return_value=False),
                patch.object(worker.torch.cuda, "device_count", return_value=0),
                patch.object(worker.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="")),
                patch.object(worker, "snapshot_download") as download,
                patch("sys.argv", ["worker", "--request", str(request)]),
                self.assertRaises(RuntimeError),
            ):
                worker.main()
            download.assert_not_called()
            facts = json.loads((root / "result-preflight.json").read_text())
            self.assertEqual(facts["status"], "failed")
            self.assertIn("cache_disk_free_below50GiB", facts["problems"])
            self.assertEqual(facts["physical_cache_path"], str((root / "cache").resolve()))

    def test_local_single_and_three_adapter_identity_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            single = reproduce.parse_adapters([directory])
            self.assertEqual(single[0]["seed"], 17)
            self.assertEqual(single[0]["adapter"]["kind"], "local")
            three = reproduce.parse_adapters(["43=" + directory, "17=" + directory, "29=" + directory])
            self.assertEqual([row["seed"] for row in three], [17, 29, 43])

    def test_remote_adapters_require_an_explicit_immutable_revision(self):
        revision = "a" * 40
        row = reproduce.parse_adapters(["17=fixture-owner/fixture-model@" + revision])[0]
        self.assertEqual(
            row["adapter"], {"kind": "public_hf", "repo_id": "fixture-owner/fixture-model", "revision": revision}
        )
        for value in (
            "fixture-owner/fixture-model",
            "fixture-owner/fixture-model@main",
            "29=fixture-owner/fixture-model@" + revision,
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                reproduce.parse_adapters([value])

    def test_incomplete_or_duplicate_seed_sets_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            for values in (
                ["17=" + directory, "29=" + directory],
                ["17=" + directory, "17=" + directory, "43=" + directory],
            ):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    reproduce.parse_adapters(values)

    def test_draft_release_stops_before_opening_any_final_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = root / "protocol.json"
            protocol.write_text(
                json.dumps(
                    {"schema_version": "gpu-evidence-public-reproduction-v1", "ready_for_public_reproduction": False}
                )
            )
            args = SimpleNamespace(
                adapter=[directory], release_protocol=protocol, output_dir=root / "output", cache_dir=None
            )
            with patch.object(reproduce.data, "build_cases") as final_data, self.assertRaises(ValueError):
                reproduce.reproduce(args)
            final_data.assert_not_called()
            self.assertFalse((root / "output").exists())

    def test_outputs_and_caches_cannot_enter_checkout(self):
        with self.assertRaises(ValueError):
            reproduce.outside_checkout(reproduce.ROOT / "generated-output")
        with self.assertRaises(ValueError):
            reproduce.outside_checkout(reproduce.ROOT)

    def test_weight_equality_cannot_hide_tampered_alpha_for_local_or_public_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"owned test weight fixture")
            config = {
                "model_name_or_path": reproduce.MODEL,
                "model_revision": reproduce.REVISION,
            }
            adapter_config = {
                "peft_type": "LORA",
                "base_model_name_or_path": reproduce.MODEL,
                "revision": reproduce.REVISION,
                "task_type": "CAUSAL_LM",
                "r": 16,
                "lora_alpha": 32,
                "target_modules": ["q_proj"],
            }
            config_path = adapter / "adapter_config.json"
            config_path.write_text(json.dumps(adapter_config))
            request = {
                "adapter_expected_sha256": worker.sha(adapter / "adapter_model.safetensors"),
                "adapter_config_expected_sha256": worker.sha(config_path),
            }
            self.assertEqual(
                worker.verify_adapter_artifacts(adapter, request, config),
                (request["adapter_expected_sha256"], request["adapter_config_expected_sha256"]),
            )
            config_path.write_text(json.dumps({**adapter_config, "lora_alpha": 64}))
            self.assertEqual(worker.sha(adapter / "adapter_model.safetensors"), request["adapter_expected_sha256"])
            base = root / "base"
            base.mkdir()
            (base / "base.safetensors").write_bytes(b"owned base weight fixture")
            native_config = root / "native.yaml"
            native_config.write_text(
                f"model_name_or_path: {reproduce.MODEL}\nmodel_revision: {reproduce.REVISION}\n"
            )
            for kind in ("local", "public_hf"):
                with self.subTest(kind=kind):
                    specification = (
                        {"kind": kind, "path": str(adapter)}
                        if kind == "local"
                        else {"kind": kind, "repo_id": "fixture-owner/fixture-adapter", "revision": "a" * 40}
                    )
                    request_path = root / (kind + ".json")
                    request_path.write_text(
                        json.dumps(
                            {
                                **request,
                                "role": "sft",
                                "seed": 17,
                                "adapter": specification,
                                "config": str(native_config),
                                "output": str(root / (kind + "-output")),
                                "cache": str(root / "cache"),
                                "prepare_only": True,
                            }
                        )
                    )
                    with (
                        patch.object(worker, "saved_resource_preflight", return_value=root / "preflight.json"),
                        patch.object(worker, "snapshot_download", side_effect=[str(base), str(adapter)]) as download,
                        patch.object(worker.PeftConfig, "from_pretrained") as parse_config,
                        patch.object(worker, "generate_rows") as generate,
                        patch("sys.argv", ["worker", "--request", str(request_path)]),
                        self.assertRaisesRegex(ValueError, "adapter config differs"),
                    ):
                        worker.main()
                    self.assertEqual(download.call_count, 1 if kind == "local" else 2)
                    self.assertTrue(all(call.kwargs["token"] is False for call in download.call_args_list))
                    parse_config.assert_not_called()
                    generate.assert_not_called()

    def test_release_requires_adapter_configuration_hash_before_final_export(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol_path = Path(directory) / "protocol.json"
            protocol = {
                "schema_version": "gpu-evidence-public-reproduction-v1",
                "ready_for_public_reproduction": True,
                "model": reproduce.MODEL,
                "model_revision": reproduce.REVISION,
                "dataset_seed": 17,
                "source_sha256": {name: reproduce.sha(reproduce.ROOT / name) for name in reproduce.SOURCE_FILES},
                "primary_frozen_registration_sha256": "a" * 64,
                "test_prompts_sha256": "b" * 64,
                "test_gold_sha256": "c" * 64,
                "adapter_weight_sha256_by_seed": {"17": "d" * 64},
            }
            protocol_path.write_text(json.dumps(protocol))
            with patch.object(reproduce.data, "build_cases") as final_data, self.assertRaisesRegex(
                ValueError, "adapter_config_sha256_by_seed"
            ):
                reproduce.read_protocol(protocol_path, [{"seed": 17}])
            final_data.assert_not_called()

    def test_preparation_timeout_preserves_failure_and_generates_no_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "adapter"
            adapter.mkdir()
            release = root / "release.json"
            release.write_text("{}\n")
            protocol = {
                "adapter_weight_sha256_by_seed": {"17": "a" * 64},
                "adapter_config_sha256_by_seed": {"17": "b" * 64},
            }

            def export_owned_fixture(destination, unused_protocol):
                destination.mkdir()
                for name in ("test.prompts.jsonl", "test.gold.jsonl", "manifest.json"):
                    (destination / name).write_text("{}\n")
                return {"scope": "owned orchestration fixture", "files": {}}

            args = SimpleNamespace(
                adapter=[str(adapter)], release_protocol=release, output_dir=root / "output", cache_dir=None
            )
            with (
                patch.object(reproduce, "read_protocol", return_value=protocol),
                patch.object(reproduce, "export_test", side_effect=export_owned_fixture),
                patch.object(
                    reproduce.subprocess,
                    "run",
                    side_effect=subprocess.TimeoutExpired(
                        "owned preparation fixture", reproduce.PREPARATION_WALL_SECONDS
                    ),
                ) as process,
                patch.object(reproduce.data, "build_cases") as final_data,
            ):
                self.assertEqual(reproduce.reproduce(args), 1)
            final_data.assert_not_called()
            self.assertEqual(process.call_args.kwargs["timeout"], reproduce.PREPARATION_WALL_SECONDS)
            environment = process.call_args.kwargs["env"]
            self.assertEqual(environment["HF_HUB_CACHE"], environment["HUGGINGFACE_HUB_CACHE"])
            self.assertEqual(environment["HF_HUB_CACHE"], str((root / "output/cache/hub").resolve()))
            completion = json.loads((root / "output/completion.json").read_text())
            self.assertEqual(completion["returncode"], 124)
            self.assertEqual(completion["model_responses_generated"], 0)
            self.assertTrue((root / "output/prepare-seed17.log").is_file())


if __name__ == "__main__":
    unittest.main()
