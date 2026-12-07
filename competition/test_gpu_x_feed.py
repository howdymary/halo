"""Synthetic feed fixtures: no network, copied post text, or real observations."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from competition.gpu_x_feed import build_feed, main

NOW = datetime(2026, 12, 7, 5, tzinfo=UTC)
POSTED = int(datetime(2026, 12, 1, tzinfo=UTC).timestamp())
BODY = "GPU rental pricing capacity availability " + " ".join(f"synthetic{index}" for index in range(40))


def post(post_id="12345", **fields):
    return {
        "id": post_id,
        "url": f"https://x.com/fixture/status/{post_id}",
        "authorUsername": "fixture",
        "createdUtc": POSTED,
        "text": BODY,
        **fields,
    }


def raw(items, captured="2026-12-07T03:00:00Z", **fields):
    return json.dumps(
        {
            "retrieved_at": captured,
            "response": {
                "data": {
                    "alexandria": [
                        {
                            "provider": "anyapi",
                            "capability": "twitter/search",
                            "data": {"output": {"data": {"items": items}}},
                        }
                    ]
                }
            },
            **fields,
        }
    ).encode()


class GpuXFeedTests(unittest.TestCase):
    def feed(self, inputs):
        return build_feed(inputs, now=NOW)

    def test_latest_snapshot_is_whole_not_maximum_or_carried_forward(self):
        result = self.feed(
            [
                ("old.json", raw([post(likeCount=100, retweetCount=30, viewCount=12000)])),
                ("new.json", raw([post(likeCount=2, replyCount=1)], "2026-12-07T04:00:00Z")),
            ]
        )
        row = result["feed"]["posts"][0]
        self.assertEqual(row["likes"], 2)
        self.assertIsNone(row["views"])
        self.assertIsNone(row["reposts"])
        self.assertEqual(row["interactions"], 3)
        self.assertTrue(row["interactions_partial"])
        self.assertFalse(row["high_engagement"])
        self.assertEqual(row["capture_count"], 2)
        self.assertEqual(result["summary"]["source_x_records"], 2)
        self.assertEqual(result["summary"]["distinct_posts"], 1)

    def test_capture_metrics_are_never_backdated_to_post_publication(self):
        row = self.feed([("old-post.json", raw([post(likeCount=700)]))])["feed"]["posts"][0]
        self.assertEqual(row["posted_at"], "2026-12-01T00:00:00+00:00")
        self.assertEqual(row["metrics_as_of"], "2026-12-07T03:00:00+00:00")
        self.assertTrue(row["high_engagement"])

    def test_future_capture_uses_older_valid_snapshot_and_keeps_quarantine_reason(self):
        result = self.feed(
            [
                ("valid.json", raw([post(likeCount=1)])),
                ("future.json", raw([post(likeCount=900)], "2026-12-08T03:00:00Z")),
            ]
        )
        self.assertEqual(result["feed"]["posts"][0]["likes"], 1)
        captures = result["provenance"]["12345"]["captures"]
        self.assertTrue(any("capture_timestamp_in_future" in row["quality_flags"] for row in captures))

    def test_future_publication_missing_and_conflicting_capture_do_not_create_metrics(self):
        fixtures = [
            raw([post(createdUtc=int(datetime(2026, 12, 8, tzinfo=UTC).timestamp()), likeCount=900)]),
            raw([post(likeCount=900)], None),
            raw([post(likeCount=900)], observed_at="2026-12-07T04:00:00Z"),
        ]
        for value in fixtures:
            with self.subTest(value=value):
                result = self.feed([("quarantined.json", value)])
                row = result["feed"]["posts"][0]
                self.assertIsNone(row["likes"])
                self.assertIsNone(row["interactions"])
                self.assertIsNone(row["metrics_as_of"])
                self.assertFalse(row["high_engagement"])
                self.assertEqual(result["summary"]["metrics_quarantined_posts"], 1)

    def test_missing_counts_are_null_and_real_zero_is_retained(self):
        result = self.feed(
            [
                ("missing.json", raw([post("12345")])),
                ("zero.json", raw([post("12346", likeCount=0, retweetCount=0, replyCount=0, quoteCount=0)])),
            ]
        )
        rows = {row["post_id"]: row for row in result["feed"]["posts"]}
        self.assertIsNone(rows["12345"]["interactions"])
        self.assertIsNone(rows["12345"]["likes"])
        self.assertEqual(rows["12346"]["interactions"], 0)
        self.assertFalse(rows["12346"]["interactions_partial"])
        self.assertIsNone(rows["12346"]["views"])

    def test_legacy_shape_and_space_utc_capture_are_supported(self):
        value = {
            "retrieved_at": "2026-12-07 03:44:46 UTC",
            "response": {
                "data": {
                    "alexandria": [
                        {
                            "provider": "scrapecreators",
                            "capability": "x/user-posts",
                            "data": {
                                "tweets": [
                                    {
                                        "rest_id": "12345",
                                        "url": "https://twitter.com/fixture/status/12345",
                                        "username": "fixture",
                                        "legacy": {
                                            "created_at": "Tue Dec 01 00:00:00 +0000 2026",
                                            "full_text": BODY,
                                            "favorite_count": 10,
                                            "retweet_count": 25,
                                            "reply_count": 1,
                                            "quote_count": 2,
                                        },
                                        "views": {"count": "10000", "state": "EnabledWithCount"},
                                    }
                                ]
                            },
                        }
                    ]
                }
            },
        }
        row = self.feed([("legacy.json", json.dumps(value).encode())])["feed"]["posts"][0]
        self.assertEqual(row["url"], "https://x.com/fixture/status/12345")
        self.assertEqual(row["views"], 10000)
        self.assertEqual(row["interactions"], 38)
        self.assertEqual(row["metrics_as_of"], "2026-12-07T03:44:46+00:00")
        self.assertTrue(row["high_engagement"])

    def test_invalid_and_conflicting_counts_remain_unknown(self):
        result = self.feed(
            [
                (
                    "bad-counters.json",
                    raw(
                        [
                            post(
                                likeCount=True,
                                retweetCount=-1,
                                replyCount="2K",
                                viewCount="12,000",
                                quoteCount=2,
                                quote_count=3,
                            )
                        ]
                    ),
                )
            ]
        )
        row = result["feed"]["posts"][0]
        self.assertIsNone(row["interactions"])
        self.assertTrue(all(row[name] is None for name in ("likes", "reposts", "replies", "quotes", "views")))
        self.assertIn("conflicting_quotes", result["provenance"]["12345"]["captures"][0]["quality_flags"])

    def test_excerpt_limits_and_no_fulltext_export(self):
        for text in (BODY, "x" * 400):
            with self.subTest(text=text):
                result = self.feed([("long.json", raw([post(text=text)]))])
                excerpt = result["feed"]["posts"][0]["excerpt"]
                self.assertLessEqual(len(excerpt), 160)
                self.assertLessEqual(len(excerpt.split()), 25)
                self.assertNotIn(text, json.dumps(result))

    def test_invalid_status_hosts_and_nonmatching_ids_are_not_post_links(self):
        result = self.feed(
            [
                (
                    "urls.json",
                    raw(
                        [
                            post("12345", url="https://x.com.evil.example/fixture/status/12345"),
                            post("12346", url="https://x.com/fixture/status/99999"),
                            post("12347"),
                        ]
                    ),
                )
            ]
        )
        self.assertEqual([row["post_id"] for row in result["feed"]["posts"]], ["12347"])

    def test_null_edit_ids_and_duplicate_body_provenance(self):
        first = raw([post(editHistoryTweetIds=None)])
        second = raw(
            [post(editHistoryTweetIds=["12345", "12344", "bad"], text=BODY + " changed")], "2026-12-07T04:00:00Z"
        )
        result = self.feed([("a.json", first), ("copy.json", first), ("b.json", second)])
        row = result["feed"]["posts"][0]
        self.assertEqual(row["capture_count"], 2)
        self.assertEqual(row["body_version_count"], 2)
        self.assertEqual(result["provenance"]["12345"]["source_record_count"], 3)
        self.assertEqual(result["provenance"]["12345"]["edit_history_status_ids"], ["12344", "12345"])

    def test_high_engagement_is_exploratory_with_independent_lexical_filters(self):
        result = self.feed(
            [
                (
                    "posts.json",
                    raw(
                        [
                            post("12345", likeCount=100),
                            post("12346", retweetCount=25),
                            post("12347", viewCount=10000),
                            post(
                                "12348", likeCount=99, retweetCount=24, viewCount=9999, text="GPU computation lecture"
                            ),
                        ]
                    ),
                )
            ]
        )
        self.assertEqual(result["summary"]["high_engagement_posts"], 3)
        self.assertEqual(result["summary"]["high_engagement_rental_or_capacity_posts"], 3)
        row = next(row for row in result["feed"]["posts"] if row["post_id"] == "12348")
        self.assertTrue(row["gpu_relevant"])
        self.assertFalse(row["rental_price_relevant"])
        self.assertFalse(row["capacity_relevant"])
        self.assertIn("do not establish GPU price impact", result["summary"]["interpretation"])

    def test_invalid_json_is_audited_without_dropping_valid_neighbors(self):
        result = self.feed([("invalid.json", b"{"), ("valid.json", raw([post()]))])
        self.assertEqual(result["summary"]["invalid_input_files"], 1)
        self.assertEqual(result["summary"]["distinct_posts"], 1)
        self.assertEqual(result["manifest"]["errors"][0]["reason"], "input_json_invalid")

    def test_cli_writes_new_outputs_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "raw"
            source.mkdir()
            (source / "source.json").write_bytes(raw([post()]))
            destination = base / "feed"
            arguments = ["feed", "--raw-dir", str(source), "--output-dir", str(destination)]
            with patch("sys.argv", arguments), redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"feed.json", "summary.json", "manifest.json", "private-provenance.json"},
            )
            self.assertEqual(json.loads((destination / "summary.json").read_text())["distinct_posts"], 1)
            with patch("sys.argv", arguments), self.assertRaises(ValueError):
                main()


if __name__ == "__main__":
    unittest.main()
