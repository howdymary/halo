"""Synthetic platform metadata fixtures; no network or real social posts."""

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from competition.gpu_social_capture import X_EPOCH, main, normalize_capture

CAPTURED = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)
PUBLISHED = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def synthetic_record():
    post_id = str(int((PUBLISHED - X_EPOCH).total_seconds() * 1000) << 22)
    url = "https://x.com/fixture/status/" + post_id
    return {
        "source_url": url,
        "post": {
            "id": post_id,
            "username": "fixture",
            "created_at": PUBLISHED.isoformat(),
            "public_metrics": {"like_count": 7, "retweet_count": 2},
            "text": "SYNTHETIC provider H100 us-east-1 on-demand announcement; this fixture is not a market observation.",
        },
        "publication_provenance": {
            "source_url": url,
            "field": "created_at",
            "value": PUBLISHED.isoformat(),
            "method": "platform_metadata",
        },
        "target_identity": {
            "provider": "SYNTHETIC",
            "sku": "H100",
            "region": "us-east-1",
            "contract": {"kind": "on-demand"},
        },
    }


class GpuSocialCaptureTests(unittest.TestCase):
    def capture(self, payload):
        with patch("competition.gpu_social_capture.datetime", wraps=datetime) as clock:
            clock.now.return_value = CAPTURED
            return normalize_capture(payload)

    def test_platform_time_consistency_does_not_authenticate_local_input(self):
        record = synthetic_record()
        record["publication_verified"] = True
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertTrue(row["publication_timestamp_consistent"])
        self.assertFalse(row["publication_verified"])
        self.assertFalse(row["selection_ready"])
        self.assertEqual(row["published_at"], PUBLISHED.isoformat())
        self.assertEqual(row["author"]["username"], "fixture")

    def test_observation_times_are_current_and_cannot_be_backdated(self):
        record = synthetic_record()
        record.update({"first_observed_at": "2000-01-01T00:00:00Z", "retrieved_at": "2000-01-01T00:00:00Z"})
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertEqual(row["first_observed_at"], CAPTURED.isoformat())
        self.assertEqual(row["retrieved_at"], CAPTURED.isoformat())

    def test_future_malformed_and_unzoned_publication_are_quarantined(self):
        for value, reason in (
            ("2026-12-06T00:00:00Z", "future_publication_timestamp"),
            ("not a date", "invalid_platform_timestamp"),
            ("2026-12-04T12:00:00", "timestamp_requires_timezone"),
        ):
            with self.subTest(value=value):
                record = synthetic_record()
                record["post"]["created_at"] = value
                row = self.capture({"records": [record]})["candidates"][0]
                self.assertIn(reason, row["quarantine_reasons"])
                self.assertFalse(row["publication_timestamp_consistent"])

    def test_created_at_requires_bound_provenance_and_status_id_agreement(self):
        record = synthetic_record()
        record["publication_provenance"]["source_url"] = "https://x.com/other/status/123"
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertIn("missing_bound_platform_publication_provenance", row["quarantine_reasons"])
        record = synthetic_record()
        record["post"]["created_at"] = "2026-12-04T12:00:02+00:00"
        record["publication_provenance"]["value"] = record["post"]["created_at"]
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertIn("platform_created_at_disagrees_with_status_id", row["quarantine_reasons"])

    def test_engagement_is_observed_snapshot_not_seven_day_label(self):
        record = synthetic_record()
        record["engagement_observed_at"] = "2026-12-11T00:00:00Z"
        row = self.capture({"records": [record]})["candidates"][0]
        snapshot = row["engagement_snapshot"]
        self.assertEqual(snapshot["observed_at"], CAPTURED.isoformat())
        self.assertEqual(snapshot["metrics"], {"like_count": 7, "retweet_count": 2})
        self.assertFalse(snapshot["is_forecast_label"])
        record["post"]["public_metrics"]["seven_day_label"] = 100
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertIsNone(row["engagement_snapshot"])

    def test_firecrawl_repost_count_is_supported_and_conflicts_are_quarantined(self):
        record = synthetic_record()
        record["post"]["public_metrics"] = {"like_count": 37, "repost_count": 4, "reply_count": 3}
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertEqual(row["engagement_snapshot"]["metrics"]["repost_count"], 4)
        record["post"]["public_metrics"]["retweet_count"] = 5
        row = self.capture({"records": [record]})["candidates"][0]
        self.assertIsNone(row["engagement_snapshot"])

    def test_articles_and_search_descriptions_never_become_post_text(self):
        output = self.capture(
            {
                "data": {
                    "web": [
                        {
                            "url": "https://example.com/article",
                            "description": "Description must not establish a post.",
                        },
                        {
                            "url": synthetic_record()["source_url"],
                            "description": "A snippet must not establish platform metadata.",
                        },
                    ]
                }
            }
        )
        self.assertIn("not_an_x_status_post", output["candidates"][0]["quarantine_reasons"])
        self.assertIn("missing_explicit_platform_post_metadata", output["candidates"][1]["quarantine_reasons"])
        self.assertTrue(all(row["evidence_excerpt"] is None for row in output["candidates"]))

    def test_unknown_or_missing_target_identity_stays_quarantined(self):
        for region in (None, "unknown", "global", ""):
            record = synthetic_record()
            record["target_identity"]["region"] = region
            row = self.capture({"records": [record]})["candidates"][0]
            self.assertIsNone(row["target_identity"])
            self.assertIn("missing_exact_provider_sku_region_contract", row["quarantine_reasons"])
            self.assertFalse(row["selection_ready"])

    def test_unknown_nested_contract_terms_are_quarantined(self):
        for contract in ({"kind": "unknown"}, {"kind": "on-demand", "terms": {"region": None}}):
            record = synthetic_record()
            record["target_identity"]["contract"] = contract
            row = self.capture({"records": [record]})["candidates"][0]
            self.assertIsNone(row["target_identity"])

    def test_invalid_post_unicode_is_quarantined_without_losing_adjacent_record(self):
        record, valid = synthetic_record(), synthetic_record()
        record["post"]["text"] = "invalid surrogate \ud800"
        record["evidence_excerpt"] = record["post"]["text"]
        valid["post"]["id"] = str(int(valid["post"]["id"]) + 1)
        valid["source_url"] = "https://x.com/fixture/status/" + valid["post"]["id"]
        valid["publication_provenance"]["source_url"] = valid["source_url"]
        rows = self.capture({"records": [record, valid]})["candidates"]
        self.assertEqual(len(rows), 2)
        self.assertIn("invalid_platform_text_unicode", rows[0]["quarantine_reasons"])
        self.assertIsNone(rows[0]["evidence_excerpt"])
        self.assertTrue(rows[1]["publication_timestamp_consistent"])

    def test_exact_excerpt_is_bounded_hashed_and_not_duplicated_per_source(self):
        record = synthetic_record()
        record["evidence_excerpt"] = record["post"]["text"]
        duplicate = copy.deepcopy(record)
        duplicate["source_url"] += "?s=20"
        output = self.capture({"records": [record, duplicate]})
        self.assertEqual(len(output["candidates"]), 1)
        self.assertEqual(output["manifest"]["duplicate_input_indices"], [1])
        row = output["candidates"][0]
        self.assertEqual(len(row["evidence_excerpt"].split()), 12)
        self.assertEqual(row["excerpt_sha256"], hashlib.sha256(row["evidence_excerpt"].encode()).hexdigest())
        self.assertNotIn("source_text", row)
        self.assertNotIn("post", row)

    def test_single_scrape_explicit_metadata_works_without_markdown_parsing(self):
        record = synthetic_record()
        metadata = {"sourceURL": record.pop("source_url"), **record}
        output = self.capture({"data": {"metadata": metadata, "markdown": "Unparsed page text."}})
        self.assertTrue(output["candidates"][0]["publication_timestamp_consistent"])
        self.assertIsNone(output["candidates"][0]["evidence_excerpt"])

    def test_cli_writes_hashed_capture_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "raw.json"
            source.write_text(json.dumps({"records": [synthetic_record()]}), encoding="utf-8")
            destination = path / "capture"
            argv = ["gpu_social_capture", "--input", str(source), "--output-dir", str(destination)]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                main()
                with self.assertRaisesRegex(ValueError, "Output exists"):
                    main()
            manifest = json.loads((destination / "manifest.json").read_text())
            candidates = (destination / "candidates.jsonl").read_bytes()
            self.assertEqual(manifest["candidates_sha256"], hashlib.sha256(candidates).hexdigest())
            self.assertEqual(manifest["eligible_records"], 0)


if __name__ == "__main__":
    unittest.main()
