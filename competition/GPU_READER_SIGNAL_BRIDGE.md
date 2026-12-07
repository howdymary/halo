# Offline reader-to-signal candidate bridge

This separate v1 adapter transports a native reader's **price claim** into a
review-pending record. It performs no inference, source request, qualification,
forecast, training, publication or integration with a locked worker. The completed
grounding experiment, protected pilot files and native monitor remain unchanged.

Every output has `status: candidate_review_pending`. `outcome` distinguishes
`answer_candidate`, `abstained` and `rejected`; none means verified, permitted,
eligible or ready for forecasting. No operational worker imports this module.

## Exact v1 input

The input is one UTF-8 JSON object with `schema_version: gpu-reader-signal-input-v1`.
It is a new explicit envelope, not an existing collector or prediction row that
can be passed through without mapping. It contains:

- `requested_field: usd_per_gpu_hour`, `unit: USD per GPU-hour`, a timezone-complete
  `information_cutoff`, and an explicit `max_source_age_seconds` between one second
  and 366 days. V1 supports only this price field and performs no unit conversion.
- `target_identity`: exactly provider, sku, gpu_model, gpu_memory_gb, gpu_count,
  region and contract. The two counts are positive integers; the other identity
  labels are explicit. Contract is a nonempty object of explicit string labels.
  Placeholder identities such as unknown are rejected. Equality does not prove
  that the source text actually describes that contract.
- `sources`: at most 32 declared collector records. Each has `source_id`, exact
  `source_text`, its UTF-8 `content_sha256`, `identity`, `unit`, `clocks` and
  `collector_record_sha256`. The latter hashes canonical JSON of the entire record
  except that hash field. `rights_review` may be null; it remains unknown and is
  never invented by this adapter.
- Source `clocks` are `published_at`, `first_observed_at`, `retrieved_at` and
  `available_at`, each a full ISO timestamp with timezone. All supplied sources
  are declared reader-visible: all body/record hashes must validate. Source clocks
  must be nonregressing, at or before cutoff, and fresh under the caller's declared
  age policy. Unknown, future or regressed clocks in even an uncited source reject
  the candidate, because the reader could have used it. V1 has no audit-only source
  pool. Uncited records remain retained and do not themselves become signals.
- `reader`: model_id, immutable 40-hex model_revision, model_frozen_at,
  template_sha256, native_parser_sha256 and explicit adapter_weight_sha256 plus
  adapter_config_sha256. Both adapter hashes must be supplied or both explicitly
  null for a base model. The declared model freeze must precede cutoff.
- Exact `rendered_prompt`, its `rendered_prompt_sha256`, `prediction_generated_at`
  and an unchanged native `prediction` row plus its canonical `prediction_sha256`.
  Generation must be at or after cutoff. These are declared clocks, not independently
  timestamped execution evidence.

The prediction interface matches the native evaluator's presentation_id,
response, error, truncated, protocol_valid, finish_reason and
rendered_prompt_sha256 fields. The response must be the native parser's final
JSON text, with exactly decision, answer, citations, reason_code and missing_fields.
The bridge never searches raw reasoning for JSON or repairs a response. Additional
prediction-row metadata remains untrusted and cannot replace collector fields.

Canonical JSON uses sorted keys, UTF-8, no ASCII escaping, no NaN/infinity and
compact separators. Duplicate object fields are rejected at every nesting level,
including inside the final response text. Helpers `canonical_sha256` and
`collector_record_sha256` document the exact hashing contract.

## Validation and limits

An answer requires a positive finite requested price, native stop/protocol flags,
no runtime error or truncation, the exact identity/unit, matching source and
prediction/prompt hashes, and citations to supplied source IDs. Each citation is
an exact nonempty quote. Duplicate source IDs or repeated citations reject the
candidate. A quote occurring more than once in its source is ambiguous and is
rejected instead of silently choosing an offset. Successful offsets count Unicode
code points, not UTF-8 bytes. No GPU-count division, taxonomy classification or
provider-contract alias matching is inferred.

**Literal presence is not semantic entailment.** This adapter does not determine
whether a quote supports the numeric answer, whether metadata matches the prose,
whether a source is true, whether a contract is executable, or whether a reader
prompt supplied the intended facts. Those require a separate review. A fabricated
model price can therefore survive syntactic transport as a review-pending claim;
it is not called grounded or qualified. Tests make that distinction explicit.

Hashes establish integrity of supplied bytes only. They do not authenticate a
collector or independently prove availability, source ownership or history.
Caller-provided clock, model and rights declarations can themselves be false.
Model-asserted verification/review fields in the final response reject its schema;
no semantic review is fabricated. `event_type` and `event_features` stay null.
No eligibility/training/redistribution flag is emitted and no existing qualifier
is called. Existing evidence normalization still needs its own independently
reviewed scope, exact source body/pointers, availability and permission decisions.

Input is limited to 512 KiB, each source body to 64 KiB and citations to 16.
Bounded raw input and all parsed decisions/failures/unknowns are retained in the
receipt. Oversize input is not expanded: the CLI retains a rejection, leaves the
original file untouched and explicitly reports that its full hash was not read.
Outputs contain private source/prompt/prediction text; retain them privately.
Only project-owned fictional fixtures belong in this source repository.

## Offline command

Inside the pinned official Halo image, from the checkout root:

```bash
python -m competition.gpu_reader_signal_bridge --input /scratch/private-envelope.json --output /scratch/new-candidate.json
python -m unittest competition.test_gpu_reader_signal_bridge -v
```

The output file must be new and outside the checkout. No input is modified or
deleted. The CLI returns 0 for an answer candidate or abstention and 2 for a
retained rejection or command-usage error. This engineering bridge is not real
X/news validation or a completed social-price forecaster. Any future deployment
needs an independently registered reader/bridge, rights-cleared data and reviewed
origin-safe features shared by both social forecasting arms.
