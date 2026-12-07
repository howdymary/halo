"""Tests for retained historical quote extraction without availability promotion."""

import hashlib
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from competition.gpu_evidence_coverage import contract_id_for, normalize_price, price_claim_sha256
from competition.gpu_price_history import extract_hubbard_snapshot


class PriceHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.observed_at = "2026-12-07T03:50:00+00:00"

    def _source(self, **changes):
        return {
            "timestamp": datetime(2026, 10, 1, 16, 1, tzinfo=UTC),
            "provider": "aws",
            "instance_type": "p4d.24xlarge",
            "gpu_type": "A100",
            "gpu_count": 8,
            "gpu_memory_gb": 40,
            "vcpus": 96,
            "ram_gb": 1152.0,
            "region": "us-east-1",
            "region_canonical": "us-east-virginia",
            "price_per_hour": 8.0,
            "is_spot": True,
            "available": True,
            "quality": "ok",
            **changes,
        }

    def _capture(self, sources, **receipt_changes):
        path = self.root / "source.parquet"
        pq.write_table(pa.Table.from_pylist(sources), path)
        raw = path.read_bytes()
        receipt = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "partition_date": "2026-10-01",
            "last_modified": "2026-10-01T16:02:00+00:00",
            "url": "https://hubbard-gpu-price-data.s3.amazonaws.com/prices/dt=2026-10-01/snapshot.parquet",
            **receipt_changes,
        }
        return path, receipt

    def _extract(self, path, receipt):
        return extract_hubbard_snapshot(path, receipt, observed_at=self.observed_at, raw_file="source.parquet")

    def test_native_price_is_divided_by_gpu_count_and_bound_to_source(self):
        path, receipt = self._capture([self._source()])
        rows, audit = self._extract(path, receipt)
        self.assertEqual(rows[0]["price"], 1.0)
        self.assertEqual(rows[0]["identity"]["region"], "us-east-1")
        self.assertEqual(rows[0]["identity"]["resources"], {"vcpus": 96, "ram_gb": 1152.0})
        self.assertEqual(rows[0]["extraction_review"]["claim_sha256"], price_claim_sha256(rows[0]))
        self.assertEqual(audit["source_rows"], 1)

    def test_source_mtime_never_promotes_historical_public_availability(self):
        path, receipt = self._capture([self._source()])
        rows, audit = self._extract(path, receipt)
        normalized = normalize_price(rows[0], now=self.observed_at, raw_root=self.root)
        self.assertFalse(audit["historical_public_availability_verified"])
        self.assertFalse(normalized["eligible_as_feature"])
        self.assertFalse(normalized["eligible_as_label"])
        self.assertIn("historical_availability_unverified", normalized["quality_reasons"])
        self.assertEqual(normalized["price_usd_per_gpu_hour"], 1.0)

    def test_inventory_unavailable_does_not_erase_a_valid_advertised_quote(self):
        path, receipt = self._capture([self._source(available=False)])
        rows, _ = self._extract(path, receipt)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["availability_flag"])

    def test_resource_bundle_changes_contract_identity(self):
        path, receipt = self._capture([self._source(), self._source(ram_gb=2048.0)])
        rows, _ = self._extract(path, receipt)
        self.assertNotEqual(contract_id_for(rows[0]["identity"]), contract_id_for(rows[1]["identity"]))

    def test_missing_region_is_retained_without_exact_identity_approval(self):
        path, receipt = self._capture([self._source(region=None)])
        rows, _ = self._extract(path, receipt)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["identity"]["region"])
        self.assertFalse(rows[0]["extraction_review"]["verified"])

    def test_conflicting_prices_with_same_available_identity_require_review(self):
        path, receipt = self._capture([self._source(), self._source(price_per_hour=12.0)])
        rows, audit = self._extract(path, receipt)
        self.assertEqual(audit["identity_collisions"], 2)
        self.assertTrue(all(not row["extraction_review"]["verified"] for row in rows))

    def test_invalid_prices_and_unknown_instrument_are_excluded(self):
        path, receipt = self._capture([self._source(price_per_hour=0), self._source(is_spot=None)])
        rows, audit = self._extract(path, receipt)
        self.assertEqual(rows, [])
        self.assertEqual(audit["skipped"]["invalid_price_or_gpu_count"], 1)
        self.assertEqual(audit["skipped"]["instrument_not_explicit"], 1)

    def test_receipt_hash_and_size_must_match_retained_bytes(self):
        path, receipt = self._capture([self._source()], sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "hash_or_size_mismatch"):
            self._extract(path, receipt)

    def test_protected_or_later_rows_are_refused_before_price_read(self):
        path, receipt = self._capture([self._source(timestamp=datetime(2026, 11, 7, tzinfo=UTC))])
        with self.assertRaisesRegex(ValueError, "post_cutoff_or_future_quote"):
            self._extract(path, receipt)


if __name__ == "__main__":
    unittest.main()
