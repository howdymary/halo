"""Synthetic retained-response fixtures; no network calls or real market observations."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from competition.gpu_grounding_corpus import build_corpus, canonical_source_url, main

CAPTURED = datetime(2026, 12, 7, 3, 0, tzinfo=UTC)
BODY = "GPU cloud rental pricing context " + " ".join("syntheticword" + str(index) for index in range(40))


def raw_response(records, *, metadata=None):
    return json.dumps(
        {
            "retrieved_at": "2026-12-07T02:00:00Z",
            "first_observed_at": "2000-01-01T00:00:00Z",
            "request": {
                "collector": "synthetic",
                "provider": "fixture-api",
                "authorization": "DO-NOT-EXPORT-REQUEST-FIELDS",
            },
            "metadata": metadata or {},
            "response": {"data": {"web": records}},
        }
    ).encode()


def document(url, text=BODY, **metadata):
    return {"url": url, "markdown": text, "metadata": metadata}


def resolve_pointer(payload, pointer):
    for field in pointer.split("/")[1:]:
        field = field.replace("~1", "/").replace("~0", "~")
        payload = payload[int(field)] if isinstance(payload, list) else payload[field]
    return payload


class GpuGroundingCorpusTests(unittest.TestCase):
    def corpus(self, inputs):
        with patch("competition.gpu_grounding_corpus.datetime", wraps=datetime) as clock:
            clock.now.return_value = CAPTURED
            return build_corpus(inputs)

    def test_scrape_body_is_hashed_recoverable_and_never_exported(self):
        payload = {
            "retrieved_at": "2026-12-07T02:00:00Z",
            "response": {
                "data": {
                    "markdown": BODY,
                    "metadata": {
                        "sourceURL": "https://gpu.example/article",
                        "provider": "SYNTHETIC",
                        "model": "H100",
                        "publishedTime": "2026-12-04T12:00:00Z",
                    },
                }
            },
        }
        raw = json.dumps(payload).encode()
        output = self.corpus([("scrape.json", raw)])
        row = output["documents"][0]
        self.assertEqual(resolve_pointer(payload, row["content_pointer"]), BODY)
        self.assertEqual(row["content_sha256"], hashlib.sha256(BODY.encode()).hexdigest())
        self.assertEqual(row["raw_file_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(row["models"], ["H100"])
        self.assertEqual(row["provider"], "SYNTHETIC")
        self.assertNotIn(BODY, json.dumps(output))
        self.assertFalse(row["source_text_exported"])

    def test_observation_clock_is_current_even_with_historical_collector_metadata(self):
        output = self.corpus([("search.json", raw_response([document("https://gpu.example/a")]))])
        row = output["documents"][0]
        self.assertEqual(row["first_observed_at"], CAPTURED.isoformat())
        self.assertEqual(row["available_at"], CAPTURED.isoformat())
        self.assertEqual(row["reported_first_observed_at"], "2000-01-01T00:00:00Z")
        self.assertEqual(row["retrieved_at"], "2026-12-07T02:00:00+00:00")
        self.assertEqual(row["retrieval_time_basis"], "collector_reported_unverified")
        self.assertNotIn("DO-NOT-EXPORT-REQUEST-FIELDS", json.dumps(output))

    def test_api_adapters_retain_real_record_and_content_pointers(self):
        anyapi = {
            "retrieved_at": "2026-12-07T02:00:00Z",
            "response": {
                "data": {
                    "alexandria": [
                        {
                            "provider": "anyapi",
                            "capability": "twitter/search",
                            "data": {
                                "output": {
                                    "data": {
                                        "items": [
                                            {
                                                "id": "1830607570488226215",
                                                "url": "https://x.com/fixture/status/1830607570488226215",
                                                "authorUsername": "fixture",
                                                "createdUtc": 1725285830,
                                                "text": BODY,
                                            }
                                        ]
                                    }
                                }
                            },
                        }
                    ]
                }
            },
        }
        creators = {
            "response": {
                "data": {
                    "alexandria": [
                        {
                            "provider": "scrapecreators",
                            "capability": "x/user-posts",
                            "data": {
                                "tweets": [
                                    {
                                        "rest_id": "1830607570488226216",
                                        "url": "https://x.com/other/status/1830607570488226216",
                                        "username": "other",
                                        "legacy": {
                                            "created_at": "Mon Sep 02 14:03:50 +0000 2024",
                                            "full_text": BODY + " additional fact",
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                }
            }
        }
        for name, payload, expected in (("api.json", anyapi, "anyapi"), ("creators.json", creators, "scrapecreators")):
            with self.subTest(name=name):
                output = self.corpus([(name, json.dumps(payload).encode())])
                row = output["documents"][0]
                self.assertIsInstance(resolve_pointer(payload, row["raw_record_pointer"]), dict)
                self.assertTrue(resolve_pointer(payload, row["content_pointer"]).startswith("GPU cloud"))
                self.assertEqual(row["collector_provider"], expected)
                self.assertEqual(row["published_at"], "2024-09-02T14:03:50+00:00")
                self.assertFalse(row["publication_verified"])

    def test_x_v2_users_and_reference_tweets_remain_in_one_split(self):
        payload = {
            "data": [
                {
                    "id": "12345",
                    "author_id": "author1",
                    "created_at": "2026-12-01T00:00:00Z",
                    "text": BODY,
                    "referenced_tweets": [{"id": "67890", "type": "quoted"}],
                }
            ],
            "includes": {
                "users": [{"id": "author1", "username": "fixture"}, {"id": "author2", "username": "other"}],
                "tweets": [
                    {
                        "id": "67890",
                        "author_id": "author2",
                        "text": "GPU hardware " + " ".join("different" + str(i) for i in range(40)),
                    }
                ],
            },
        }
        rows = self.corpus([("v2.json", json.dumps(payload).encode())])["documents"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["author"], "fixture")
        self.assertEqual(rows[0]["split_group_id"], rows[1]["split_group_id"])

    def test_broad_context_and_snippets_remain_unqualified_without_contract_identity(self):
        payload = {
            "data": {
                "web": [
                    {
                        "url": "https://gpu.example/context",
                        "description": "GPU cloud pricing announcement",
                        "publication_verified": True,
                    }
                ]
            }
        }
        output = self.corpus([("snippet.json", json.dumps(payload).encode())])
        row = output["documents"][0]
        self.assertEqual(row["content_kind"], "search_snippet")
        self.assertIn("full_source_body_missing", row["quality_reasons"])
        self.assertFalse(row["publication_verified"])
        self.assertFalse(row["eligible_for_supervised_training"])
        self.assertTrue(row["rights_review_required"])
        self.assertFalse(row["public_text_redistribution_approved"])
        self.assertEqual(output["coverage"]["supervised_examples"], 0)

    def test_date_only_cached_and_future_times_do_not_become_historical_availability(self):
        records = [
            document("https://first.example/a", published_at="2026-12-04", cachedAt="2020-01-01T00:00:00Z"),
            document("https://second.example/a", published_at="2099-12-01T00:00:00Z"),
            document("https://third.example/a", published_at="2026-12-04T12:00:00"),
        ]
        rows = self.corpus([("dates.json", raw_response(records))])["documents"]
        self.assertIsNone(rows[0]["published_at"])
        self.assertEqual(rows[0]["publication_date"], "2026-12-04")
        self.assertTrue(all(row["available_at"] == CAPTURED.isoformat() for row in rows))
        self.assertIn("publication_timestamp_in_future", rows[1]["quality_reasons"])
        self.assertIsNone(rows[1]["published_at"])
        self.assertIn("publication_timestamp_invalid_or_unzoned", rows[2]["quality_reasons"])

    def test_conflicting_publication_fields_are_not_silently_selected(self):
        record = document("https://gpu.example/conflict", published_at="2026-12-04T00:00:00Z")
        record["created_at"] = "2026-12-03T00:00:00Z"
        row = self.corpus([("conflict.json", raw_response([record]))])["documents"][0]
        self.assertIsNone(row["published_at"])
        self.assertIn("conflicting_publication_metadata", row["quality_reasons"])

    def test_canonical_urls_preserve_identity_parameters_and_reject_private_hosts(self):
        self.assertEqual(
            canonical_source_url("https://Example.com/a?utm_source=x&id=2#section"), "https://example.com/a?id=2"
        )
        for url in (
            "http://example.com/a",
            "https://127.0.0.1/a",
            "https://private.internal/a",
            "https://user:pass@example.com/a",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                canonical_source_url(url)

    def test_same_status_and_normalized_content_deduplicate_without_deleting_rows(self):
        records = [
            document("https://twitter.com/oldname/status/12345?s=20"),
            document("https://x.com/newname/status/12345", "Different version of the same source"),
            document("https://elsewhere.example/a", "  " + BODY.upper().replace(" ", "\n") + "!!!"),
        ]
        rows = self.corpus([("duplicates.json", raw_response(records))])["documents"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["duplicate_cluster_id"] for row in rows}), 1)
        self.assertEqual(sum(row["duplicate_of"] is not None for row in rows), 2)

    def test_full_body_is_preferred_to_search_snippet_in_same_source_cluster(self):
        records = [
            {"url": "https://gpu.example/a", "description": "GPU cloud " * 100},
            document("https://gpu.example/a"),
        ]
        output = self.corpus([("versions.json", raw_response(records))])
        snippet, full = output["documents"]
        self.assertEqual(snippet["duplicate_of"], full["document_id"])
        self.assertIsNone(full["duplicate_of"])
        self.assertEqual(output["coverage"]["unique_full_text_candidate_clusters"], 1)
        self.assertFalse(full["eligible_for_supervised_training"])

    def test_near_duplicate_chain_is_transitive_before_split_assignment(self):
        texts = [
            " ".join("word" + str(i) for i in range(start, stop)) for start, stop in ((0, 100), (0, 110), (10, 110))
        ]
        records = [document(f"https://source{i}.example/a", text) for i, text in enumerate(texts)]
        output = self.corpus([("chain.json", raw_response(records))])
        self.assertEqual(len({row["duplicate_cluster_id"] for row in output["documents"]}), 1)
        self.assertEqual(len({row["provisional_split"] for row in output["documents"]}), 1)
        self.assertEqual(output["coverage"]["duplicate_edges"]["near_duplicate"], 2)

    def test_source_event_family_relations_form_connected_components(self):
        records = [
            document("https://a.example/1", "one", event_id="event-a"),
            document("https://a.example/2", "two", event_id="event-b"),
            document("https://b.example/1", "three", event_id="event-b", family="family-z"),
            document("https://c.example/1", "four", family="family-z"),
        ]
        inputs = [("groups.json", raw_response(records))]
        output = self.corpus(inputs)
        self.assertEqual(len({row["split_group_id"] for row in output["documents"]}), 1)
        self.assertIn("fewer_than_three_independent_split_groups", output["coverage"]["warnings"])
        replay = self.corpus(list(reversed(inputs)))
        self.assertEqual(
            [row["provisional_split"] for row in output["documents"]],
            [row["provisional_split"] for row in replay["documents"]],
        )

    def test_malformed_records_unicode_and_json_are_audited_without_losing_other_files(self):
        invalid = document("https://bad.example/a", "invalid \ud800 source")
        inputs = [
            ("bad.json", b"not json"),
            ("rows.json", raw_response([None, invalid, document("https://good.example/a")])),
        ]
        output = self.corpus(inputs)
        self.assertEqual(len(output["documents"]), 4)
        self.assertTrue(any("invalid_record_shape" in row["quality_reasons"] for row in output["documents"]))
        self.assertTrue(any("invalid_source_text_unicode" in row["quality_reasons"] for row in output["documents"]))
        self.assertEqual(output["coverage"]["lexical_relevance_tiers"]["gpu_commercial_context"], 1)

    def test_deeply_nested_json_is_audited_without_losing_adjacent_file(self):
        deep = ('{"nested":' * 2000 + "0" + "}" * 2000).encode()
        output = self.corpus([("deep.json", deep), ("good.json", raw_response([document("https://gpu.example/a")]))])
        self.assertEqual(len(output["documents"]), 2)
        deep_row = next(row for row in output["documents"] if row["raw_file"] == "deep.json")
        self.assertFalse(deep_row["eligible_for_supervised_training"])
        self.assertIsNone(deep_row["content_sha256"])
        self.assertEqual(output["coverage"]["source_document_candidates"], 1)

    def test_parser_recursion_error_is_audited_independently_of_interpreter_limit(self):
        original_loads = json.loads

        def decode(raw, **kwargs):
            if raw == b'{"deep_fixture":true}':
                raise RecursionError("synthetic_parser_recursion")
            return original_loads(raw, **kwargs)

        inputs = [
            ("deep.json", b'{"deep_fixture":true}'),
            ("good.json", raw_response([document("https://gpu.example/a")])),
        ]
        with patch("competition.gpu_grounding_corpus.json.loads", side_effect=decode):
            output = self.corpus(inputs)
        self.assertEqual(len(output["documents"]), 2)
        self.assertEqual(output["coverage"]["record_kinds"]["input_error"], 1)
        self.assertEqual(output["coverage"]["source_document_candidates"], 1)
        failed = next(row for row in output["documents"] if row["record_kind"] == "input_error")
        self.assertIn("input_json_invalid_or_unsupported", failed["quality_reasons"])

    def test_short_post_title_equal_to_body_is_not_exported_as_metadata(self):
        body = "GPU rental pricing changed today."
        record = document("https://x.com/fixture/status/12345", body)
        record["title"] = body
        output = self.corpus([("post.json", raw_response([record]))])
        row = output["documents"][0]
        self.assertNotIn(body, json.dumps(output))
        self.assertNotIn("title", row)
        self.assertEqual(row["title_sha256"], hashlib.sha256(body.encode()).hexdigest())

    def test_nested_provider_failures_are_audited_without_error_message_exports(self):
        payload = {
            "response": {
                "data": {
                    "alexandria": [
                        {
                            "provider": "fixture-api",
                            "capability": "twitter/search",
                            "upstreamStatus": 429,
                            "data": {
                                "output": {"success": False, "error": "SECRET-ERROR-MESSAGE", "data": {"items": []}}
                            },
                        }
                    ]
                }
            }
        }
        output = self.corpus([("failed-api.json", json.dumps(payload).encode())])
        row = output["documents"][0]
        self.assertEqual(row["record_kind"], "collector_error")
        self.assertEqual(row["collector_upstream_status"], 429)
        self.assertIn("collector_reported_error", row["quality_reasons"])
        self.assertEqual(output["coverage"]["source_document_candidates"], 0)
        self.assertNotIn("SECRET-ERROR-MESSAGE", json.dumps(output))

    def test_error_body_is_not_reviewable_or_preferred_over_valid_same_source(self):
        url = "https://gpu.example/a"
        for good in (document(url), {"url": url, "description": "GPU cloud pricing context"}):
            with self.subTest(kind="full" if "markdown" in good else "snippet"):
                failed = json.loads(raw_response([document(url, BODY * 3)]))
                failed["response"]["success"] = False
                output = self.corpus(
                    [
                        ("a-error.json", json.dumps(failed).encode()),
                        ("b-good.json", raw_response([good])),
                        ("z-invalid.json", b"invalid json"),
                    ]
                )
                error_row, good_row, _ = output["documents"]
                self.assertEqual(error_row["record_kind"], "collector_error")
                self.assertIsNotNone(error_row["content_sha256"])
                self.assertFalse(error_row["full_text_candidate_for_review"])
                self.assertEqual(error_row["duplicate_of"], good_row["document_id"])
                self.assertIsNone(good_row["duplicate_of"])
                self.assertEqual(output["coverage"]["full_text_candidates_for_review"], int("markdown" in good))
                self.assertEqual(output["coverage"]["independent_split_groups"], 1)
                self.assertEqual(output["coverage"]["total_audit_split_groups"], 2)
                self.assertEqual(sum(output["coverage"]["split_documents"].values()), 1)
                self.assertEqual(sum(output["coverage"]["audit_split_rows"].values()), 3)

    def test_alexandria_timeout_without_data_preserves_status_and_entry_pointer(self):
        payload = {
            "response": {
                "data": {
                    "alexandria": [
                        {
                            "provider": "anyapi",
                            "capability": "twitter/search",
                            "error": {
                                "code": "deadline_exceeded",
                                "status": 504,
                                "message": "DO-NOT-EXPORT-ERROR-MESSAGE",
                            },
                        }
                    ]
                }
            }
        }
        output = self.corpus([("timeout.json", json.dumps(payload).encode())])
        row = output["documents"][0]
        self.assertEqual(row["record_kind"], "collector_error")
        self.assertEqual(row["collector_upstream_status"], 504)
        self.assertEqual(row["collector_provider"], "anyapi")
        self.assertEqual(resolve_pointer(payload, row["raw_record_pointer"])["error"]["status"], 504)
        self.assertNotIn("collector_empty_or_unsupported_result_set", row["quality_reasons"])
        self.assertEqual(output["coverage"]["independent_split_groups"], 0)
        self.assertEqual(output["coverage"]["total_audit_split_groups"], 1)
        self.assertNotIn("DO-NOT-EXPORT-ERROR-MESSAGE", json.dumps(output))

    def test_amd_family_tokens_are_heuristic_context_without_semantic_approval(self):
        for token in ("amd", "mi300x", "mi325x", "mi350", "mi350x", "mi355x"):
            with self.subTest(token=token):
                row = self.corpus(
                    [("amd.json", raw_response([document("https://gpu.example/amd", token + " cloud rental price")]))]
                )["documents"][0]
                self.assertIn(token, row["lexical_relevance"]["gpu_keywords"])
                self.assertEqual(row["lexical_relevance"]["tier"], "gpu_commercial_context")
                self.assertFalse(row["lexical_relevance"]["semantically_verified"])

    def test_cli_outputs_only_metadata_hashes_and_optional_x_ids_and_refuses_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "raw"
            inputs.mkdir()
            (inputs / "response.json").write_bytes(raw_response([document("https://x.com/fixture/status/12345")]))
            output = root / "normalized"
            argv = ["gpu_grounding_corpus", "--input-dir", str(inputs), "--output-dir", str(output)]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as stdout:
                main()
                with self.assertRaisesRegex(ValueError, "must be new"):
                    main()
            self.assertNotIn(BODY, stdout.getvalue())
            self.assertFalse((output / "x-ids.txt").exists())
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(
                manifest["artifacts"]["documents.jsonl"]["sha256"],
                hashlib.sha256((output / "documents.jsonl").read_bytes()).hexdigest(),
            )
            argv[argv.index(str(output))] = str(root / "ids-export")
            with patch("sys.argv", argv + ["--export-x-ids"]), redirect_stdout(io.StringIO()):
                main()
            self.assertEqual((root / "ids-export" / "x-ids.txt").read_text(), "12345\n")


if __name__ == "__main__":
    unittest.main()
