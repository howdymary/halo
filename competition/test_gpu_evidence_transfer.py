"""Portable transfer equality checks use sealed bytes and no model responses."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition import gpu_evidence_transfer_data as transfer


class PortableTransferTests(unittest.TestCase):
    def test_current_generator_exports_identical_sealed_gold_and_prompt_bytes(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(transfer.main_data, "build_cases") as final_data:
            manifest = transfer.write_transfer(Path(directory) / "transfer")
            final_data.assert_not_called()
            self.assertTrue(manifest["byte_equality_with_sealed_export_verified"])
            self.assertEqual(
                manifest["original_main_generator_sha256"],
                "40b29b937ba485aa64f7c353613d0666bf3b41a48367813b3e7c4ee7a17d9c14",
            )
            self.assertEqual(
                manifest["sealed_transfer_generator_sha256"],
                "ef05c7a8dd4009cf73a96dc709b5956e4832f71b9581a7621f5797a8d2d34a48",
            )
            for name, expected in transfer.SEALED_FILES.items():
                self.assertEqual(
                    hashlib.sha256((Path(directory) / "transfer" / name).read_bytes()).hexdigest(), expected
                )
            self.assertEqual(manifest["case_set_sha256"], transfer.SEALED_CASE_SET_SHA256)
            self.assertEqual(manifest["prompt_set_sha256"], transfer.SEALED_PROMPT_SET_SHA256)

    def test_changed_case_or_prompt_cannot_be_silently_regenerated(self):
        cases = transfer.build_transfer()
        prompts = transfer.main_data.build_presentations(cases)
        transfer.sealed_bytes(cases, prompts)
        altered = copy.deepcopy(cases)
        altered[0]["question"] += " different"
        with self.assertRaises(ValueError):
            transfer.sealed_bytes(altered, prompts)
        changed = copy.deepcopy(prompts)
        changed[0]["messages"][-1]["content"] += " "
        with self.assertRaises(ValueError):
            transfer.sealed_bytes(cases, changed)

    def test_no_training_export_and_no_review_metadata_enters_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "transfer"
            transfer.write_transfer(root)
            self.assertFalse((root / "train.jsonl").exists())
            rows = [json.loads(line) for line in (root / "transfer.prompts.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 240)
            self.assertTrue(
                all(row["split"] == "transfer" and "gold" not in row and "review_status" not in row for row in rows)
            )
            self.assertTrue(
                all([message["role"] for message in row["messages"]] == ["system", "user"] for row in rows)
            )


if __name__ == "__main__":
    unittest.main()
