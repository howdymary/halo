"""Portably reproduce the byte-sealed owned transfer set; never train or generate model responses."""

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from competition import gpu_grounding_data as main_data
from competition import gpu_grounding_eval as scorer

VERSION = "gpu-grounding-owned-format-transfer-v1"
SEED = 991
INDICES = tuple(range(1000, 1020))
DEPENDENCIES = {
    "gpu_grounding_data.py": "40b29b937ba485aa64f7c353613d0666bf3b41a48367813b3e7c4ee7a17d9c14",
    "gpu_grounding_eval.py": "b74faafd539c933de9115dcce27c85b103ae892adf4c37d874fa375f9fb3a3ed",
}
CURRENT_MAIN_DATA_SHA256 = "6876b1754b456b2303a56e51154475ba13a1e31608f2f29284afc2965e5acb2e"
SEALED_MANIFEST_SHA256 = "ba783da0142d9b69be7b9955ebb130fabe4fedf8c85a24922f79f4dc47503f8e"
SEALED_TRANSFER_GENERATOR_SHA256 = "ef05c7a8dd4009cf73a96dc709b5956e4832f71b9581a7621f5797a8d2d34a48"
SEALED_CASE_SET_SHA256 = "61c67a4149bcc692396a2fd8ecfc1937a2b855c08792f26d0924fb36e6cda8e2"
SEALED_PROMPT_SET_SHA256 = "884ad89d4112cb5fd4738ee55132a0b203e3b5aaab2b9e935a2543de41e3a058"
SEALED_FILES = {
    "transfer.gold.jsonl": "0d936845345da34ecc60192b0d95a1f50f7cb5ce67ad19454dd84a8ea072a2b5",
    "transfer.prompts.jsonl": "c076522a150aa4d038bebab876bfd649996aed5f25d0a999152d52ffa579eb45",
}
SEALED_CROSS_REVIEW_SHA256 = "c62ec19b7d97dcd837bec5272759702fdc19570ed7aef7c66ea08711ad407a1a"
SCOPE = "Owned fictional novel-source-format and new-factgraph transfer; not natural X/news validation or forecasting evidence."

# A style is assigned to one family before rendering. The messages retain the
# registered question and outer prompt; only the supplied record bodies change.
STYLES = (
    (
        "supplier_email",
        "To the purchasing desk,\nOur advertised offer is issued by {p} for {g} in {r}, on {t} terms. {count} {price}\nPublication took place at {pub}; effectiveness begins at {e}. Public availability of this text was first verified at {v}.\nRegards, the fictional supplier. ({sid})",
    ),
    (
        "meeting_minutes",
        "Minutes concerning quotation {sid}: the supplier was identified as {p}, the location as {r}, and the accelerator model as {g}. The participants recorded the {t} contract category. {price} {count} The notice was published at {pub}. Its rate takes effect at {e}. The first verification that it was publicly available occurred at {v}.",
    ),
    (
        "support_ticket",
        "Ticket {sid}, advertised rental details.\nCustomer: Which provider and region?\nAgent: {p}, in {r}; the GPU designation is {g} and the rental category is {t}.\nAgent: {count} {price}\nTimeline note: published at {pub}, effective from {e}, first verified publicly available at {v}.",
    ),
    (
        "telephone_transcript",
        "Fictional call log {sid}. Clerk: The catalog offer belongs to {p} and covers {g} in {r} with {t} terms. Buyer: What is the allocation and quoted rate? Clerk: {count} {price} The publication time was {pub}; the start of price effectiveness was {e}; the first verified public-availability time was {v}.",
    ),
    (
        "rental_addendum",
        "Addendum {sid} to an advertised offer. The named provider, {p}, identifies {r} as the service region and {g} as the GPU model. The applicable category is {t}. {count} {price} The publication is dated {pub}; the quote becomes effective at {e}. Public availability was first verified at {v}.",
    ),
    (
        "operations_handover",
        "Handover note for {sid}: {p} lists {g} capacity in {r}, under the {t} category. {price} {count} The next operator should read the three different clocks as follows: publication {pub}; effective quote start {e}; first verified public availability {v}.",
    ),
    (
        "purchasing_memo",
        "Purchasing memorandum, reference {sid}. We recorded an advertised {t} quote from {p} for the {g} configuration in {r}. {count} {price} The publication event occurred at {pub}. Effectiveness starts at {e}. The record's first verified availability to the public is {v}.",
    ),
    (
        "bulletin_script",
        "Market bulletin script for fictional quote {sid}. The supplier is {p}. The geography is {r}. The GPU is {g}; the contract category is {t}. {price} {count} Publication: {pub}. Effective-start timestamp: {e}. Earliest verified public-availability timestamp: {v}.",
    ),
    (
        "quote_cover_letter",
        "Dear procurement team,\nPlease find the advertised quotation {sid} from {p}. It concerns {g} in {r} and uses {t} terms. {count} {price} We published this at {pub}; its pricing is effective from {e}. First verified public availability is recorded at {v}.",
    ),
    (
        "fact_sheet_paragraph",
        "Fact sheet {sid} concerns the rental offer of {p}. Its region is {r}, its GPU model is {g}, and its contract category is {t}. {price} {count} The published-at clock reads {pub}; the effective-from clock reads {e}; the first-verified-public-availability clock reads {v}.",
    ),
    (
        "catalogue_annotation",
        "Annotation to fictional catalogue record {sid}: this advertised quote is attributed to {p} and applies to {g} in {r} on {t} terms. {count} {price} Publication occurred at {pub}. The stated effective date is {e}. Public availability was first confirmed at {v}.",
    ),
    (
        "commercial_qa",
        "Commercial question sheet {sid}. Who offers what, where, and on which terms? {p} offers {g} in {r} using {t} terms. What is stated about allocation and advertised price? {count} {price} Which clocks apply? Publication at {pub}; price effective at {e}; first verified public availability at {v}.",
    ),
    (
        "dispatch_note",
        "Dispatch record {sid}, issued for an advertised compute quote: provider {p}; location {r}; model {g}; category {t}. {price} {count} This notice was published at {pub}. The quote's effective period begins at {e}. Its first verified public availability was at {v}.",
    ),
    (
        "proforma_estimate",
        "Pro forma rental estimate {sid}, recording an advertised quote. Supplier: {p}. GPU model: {g}. Region: {r}. Category: {t}. {count} {price} Publication timestamp {pub} and effective-start timestamp {e} are distinct from the first verified public-availability timestamp, {v}.",
    ),
    (
        "service_desk_recap",
        "Service-desk recap of quotation {sid}: the provider was {p}; the advertised configuration used {g} in {r}, with {t} terms. {price} {count} The publication was made at {pub}, the price starts applying at {e}, and public availability was first verified at {v}.",
    ),
    (
        "offer_registry_note",
        "Registry note {sid}. For the offer attributed to {p}, the region is {r} and the specified GPU is {g}. The contract category is {t}. {count} {price} The register gives {pub} for publication, {e} for effectiveness, and {v} for first verified public availability.",
    ),
    (
        "supplier_interview",
        "Interview extract attached to {sid}. Representative: Our provider name is {p}; this advertised {t} offer concerns {g} in {r}. {price} {count} We give three timestamps: published {pub}; effective {e}; first verified publicly available {v}.",
    ),
    (
        "order_desk_brief",
        "Order-desk briefing {sid}: identify the offer as {p}'s {t} advertisement for {g}, located in {r}. {count} {price} The publication date and time are {pub}. The quote is effective starting {e}. Its first verified public-availability date and time are {v}.",
    ),
    (
        "commercial_notice",
        "Notice {sid} concerns {p}, {r}, and the GPU model {g}. It advertises a {t} rental offer. {price} {count} Publication happened at {pub}; rate effectiveness begins at {e}. First verification of public availability happened at {v}.",
    ),
    (
        "assurance_summary",
        "Assurance summary for fictional advertisement {sid}: supplier {p}, accelerator model {g}, service region {r}, rental class {t}. {count} {price} The source was published at {pub}. The quoted rate is effective from {e}. First verified public availability is timestamped {v}.",
    ),
)
PRICE_FORMS = (
    "The advertised charge for {u} is {a} USD.",
    "The advertised amount is {a} US dollars for {u}.",
    "The quotation prices {u} at {a} USD.",
    "For {u}, the quoted total is USD {a}.",
    "A sum of {a} dollars (USD) is advertised for {u}.",
    "Its quoted rate is {a} USD, covering {u}.",
    "The quoted consideration for {u} equals {a} USD.",
    "In United States dollars, the advertised cost of {u} is {a}.",
    "The price offered is {a} USD for the scope of {u}.",
    "The rate line assigns USD {a} to {u}.",
    "For the duration and allocation of {u}, the quoted amount is {a} USD.",
    "The answer on price is {a} USD for {u}.",
    "The advertised sum totals {a} USD when the billing scope is {u}.",
    "This estimate quotes {u} for {a} USD.",
    "The offer asks {a} USD in exchange for {u}.",
    "The recorded rate allocates {a} USD to {u}.",
    "The quoted figure, {a} USD, applies to {u}.",
    "The advertisement values {u} at {a} USD.",
    "An advertised {a} USD amount covers {u}.",
    "The stated price basis is {u}, with an amount of {a} USD.",
)
COUNT_FORMS = (
    "A single instance contains {n} GPUs of model {g}.",
    "Each instance has {n} GPUs, all designated {g}.",
    "The allocation within one instance is {n} GPUs of the {g} model.",
    "There are {n} GPUs in each instance, and their model is {g}.",
    "Each instance comprises {n} GPUs identified as {g}.",
    "The per-instance inventory is {n} GPUs, model {g}.",
    "One instance includes {n} GPUs bearing the {g} designation.",
    "The instance-level count is {n} GPUs of type {g}.",
    "A whole instance provides {n} GPUs, each a {g}.",
    "For every instance the GPU quantity is {n} GPUs, model {g}.",
    "The hardware allocation for an instance is {n} GPUs of model {g}.",
    "For one instance, the stated quantity is {n} GPUs, all {g}.",
    "An individual instance consists of {n} GPUs named {g}.",
    "The quoted instance configuration contains {n} GPUs of model {g}.",
    "The instance is configured with {n} GPUs, whose model is {g}.",
    "An instance's allocation is {n} GPUs identified by {g}.",
    "The allocation is {n} GPUs in one instance; the GPU type is {g}.",
    "Count {n} GPUs for a complete instance of the {g} configuration.",
    "At the instance level, {n} GPUs of model {g} are specified.",
    "The declared equipment per instance is {n} GPUs of type {g}.",
)


def assert_dependencies():
    modules = {"gpu_grounding_data.py": main_data, "gpu_grounding_eval.py": scorer}
    for name, expected in DEPENDENCIES.items():
        allowed = {expected, CURRENT_MAIN_DATA_SHA256} if name == "gpu_grounding_data.py" else {expected}
        if hashlib.sha256(Path(modules[name].__file__).read_bytes()).hexdigest() not in allowed:
            raise ValueError("Transfer preparation requires the registered frozen source: " + name)


def render_source(source, style_index):
    source = copy.deepcopy(source)
    scope = "one whole instance for one hour" if source["raw_unit"] == "instance-hour" else "one GPU for one hour"
    values = {
        "sid": source["source_id"],
        "p": source["provider"],
        "g": source["gpu"],
        "r": source["region"],
        "t": source["contract_type"],
        "n": source["gpus_per_instance"],
        "a": source["raw_price_usd"],
        "u": scope,
        "pub": source["published_at"],
        "e": source["effective_at"],
        "v": source["first_verified_available_at"],
    }
    values["price"] = PRICE_FORMS[style_index].format(**values)
    values["count"] = COUNT_FORMS[style_index].format(**values)
    name, template = STYLES[style_index]
    body = template.format(**values)
    source.update(body=body, sha256=hashlib.sha256(body.encode()).hexdigest(), style=name)
    anchors = {
        "price": [source["raw_price_usd"], scope],
        "count": [f"{source['gpus_per_instance']} GPUs"],
        "verified": [source["first_verified_available_at"]],
    }
    return source, anchors


def build_transfer():
    assert_dependencies()
    cases = []
    for style_index, index in enumerate(INDICES):
        originals = main_data._family_cases(index, "transfer", SEED)
        mapping = {source["source_id"]: render_source(source, style_index) for source in originals[0]["sources"]}
        for original in originals:
            case = copy.deepcopy(original)
            case["schema_version"] = VERSION
            case["sources"] = [mapping[source["source_id"]][0] for source in original["sources"]]
            case["source_format_id"] = STYLES[style_index][0]
            case["scope"] = SCOPE
            case["review_status"] = "model_assisted_authored_semantic_and_symbolic_QA_required"
            for proof_key in ("required_citations",):
                for requirement in case["gold"][proof_key]:
                    source, anchors = mapping[requirement["source_id"]]
                    if case["gold"]["reason_code"] == "not_verified_at_cutoff":
                        required = anchors["verified"]
                    elif case["requested_field"] == "gpu_count":
                        required = anchors["count"]
                    else:
                        required = anchors["price"] + (
                            anchors["count"] if source["raw_unit"] == "instance-hour" else []
                        )
                    requirement["anchors"] = required
            case["gold"]["acceptable_citation_sets"] = [copy.deepcopy(case["gold"]["required_citations"])]
            cases.append(case)
    return cases


def symbolic_qa(cases):
    """Check preserved facts independently of surface grammar; no LLM response is generated."""
    # Check ID disjointness from the fixed generator's identity rule without
    # constructing or opening the main final-test questions and gold.
    main_families = {f"fixture-{index:03d}" for index in range(120)}
    main_source_ids = {
        "S-" + main_data.digest({"family": index, "seed": 17})[:8] + "-" + suffix
        for index in range(120)
        for suffix in ("a", "b", "c", "d")
    }
    transfer_families = {case["family_id"] for case in cases}
    if len(cases) != 80 or len(transfer_families) != 20 or transfer_families & main_families:
        raise ValueError("Transfer family cardinality or disjointness failed")
    families = Counter(case["family_id"] for case in cases)
    if set(families.values()) != {4}:
        raise ValueError("Each transfer family must have exactly four questions")
    for case in cases:
        index = int(case["family_id"].removeprefix("fixture-"))
        original = next(
            row for row in main_data._family_cases(index, "transfer", SEED) if row["case_id"] == case["case_id"]
        )
        if case["question"] != original["question"]:
            raise ValueError("Transfer question wording changed")
        for key in ("decision", "answer", "reason_code", "missing_fields"):
            if case["gold"][key] != original["gold"][key]:
                raise ValueError("Transfer substantive gold changed: " + key)
        for source in case["sources"]:
            if source["source_id"] in main_source_ids:
                raise ValueError("A transfer source overlaps the main corpus")
            old = next(row for row in original["sources"] if row["source_id"] == source["source_id"])
            for key in (
                "provider",
                "gpu",
                "region",
                "contract_type",
                "gpus_per_instance",
                "raw_price_usd",
                "raw_unit",
                "effective_at",
                "published_at",
                "first_verified_available_at",
            ):
                if (
                    source[key] != old[key]
                    or str(source[key]) not in source["body"]
                    and key not in ("raw_unit", "gpus_per_instance")
                ):
                    raise ValueError("A canonical source fact changed or vanished: " + key)
            scope = (
                "one whole instance for one hour" if source["raw_unit"] == "instance-hour" else "one GPU for one hour"
            )
            if scope not in source["body"] or f"{source['gpus_per_instance']} GPUs" not in source["body"]:
                raise ValueError("The rendered source omits explicit unit or per-instance GPU count semantics")
            if (
                source["body"] == old["body"]
                or hashlib.sha256(source["body"].encode()).hexdigest() != source["sha256"]
            ):
                raise ValueError("Transfer body did not change or its hash is wrong")
        if not scorer.score_response(case, main_data.canonical_response(case))["strict_record_success"]:
            raise ValueError("A canonical transfer response does not satisfy the frozen scorer")
        if case["task_type"] == "price_at_cutoff":
            supported = case["gold"]["required_citations"][0]["source_id"]
            selected = next(row for row in case["sources"] if row["source_id"] == supported)
            for clock in ("effective_at", "first_verified_available_at"):
                if selected[clock] > case["cutoff_at"]:
                    raise ValueError("The selected quote was not eligible at cutoff")
            candidates = [
                row
                for row in case["sources"]
                if row["provider"] == selected["provider"]
                and row["effective_at"] <= case["cutoff_at"]
                and row["first_verified_available_at"] <= case["cutoff_at"]
            ]
            if selected["effective_at"] != max(row["effective_at"] for row in candidates):
                raise ValueError("A later eligible quote was skipped")
            actual = Decimal(selected["raw_price_usd"]) / (
                selected["gpus_per_instance"] if selected["raw_unit"] == "instance-hour" else 1
            )
            if actual != Decimal(case["gold"]["answer"]["usd_per_gpu_hour"]):
                raise ValueError("Per-instance conversion differs from transfer gold")
    for family in transfer_families:
        members = [case for case in cases if case["family_id"] == family]
        if Counter(case["gold"]["decision"] for case in members) != {"answer": 2, "insufficient_evidence": 2}:
            raise ValueError("Transfer answerability mixture changed")
    return {
        "status": "passed",
        "base_questions": len(cases),
        "families": len(transfer_families),
        "canonical_oracle_checks": len(cases),
        "model_predictions_generated": 0,
    }


def sealed_bytes(cases, prompts):
    if main_data.digest(cases) != SEALED_CASE_SET_SHA256 or main_data.digest(prompts) != SEALED_PROMPT_SET_SHA256:
        raise ValueError("Portable cases or prompts differ from the sealed reviewed transfer set")
    blobs = {
        name: "".join(main_data.canonical_json(row) + "\n" for row in rows).encode()
        for name, rows in (("transfer.gold.jsonl", cases), ("transfer.prompts.jsonl", prompts))
    }
    if any(hashlib.sha256(body).hexdigest() != SEALED_FILES[name] for name, body in blobs.items()):
        raise ValueError("Portable prompt/gold file bytes differ from the sealed export")
    return blobs


def write_transfer(output_dir):
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Transfer output must be fresh and immutable")
    destination.mkdir(parents=True, exist_ok=True)
    cases = build_transfer()
    qa = symbolic_qa(cases)
    prompts = main_data.build_presentations(cases)
    for name, body in sealed_bytes(cases, prompts).items():
        (destination / name).write_bytes(body)
    source_index = {source["source_id"]: source for case in cases for source in case["sources"]}
    preview = []
    for index in INDICES:
        case = next(row for row in cases if row["family_id"] == f"fixture-{index:03d}")
        preview.append(
            {
                "family_id": case["family_id"],
                "source_format_id": case["source_format_id"],
                "sources": case["sources"],
                "questions_and_gold": [
                    {"question": row["question"], "gold": row["gold"]}
                    for row in cases
                    if row["family_id"] == case["family_id"]
                ],
            }
        )
    (destination / "semantic-review-pack.json").write_text(json.dumps(preview, indent=2) + "\n")
    manifest = {
        "schema_version": "gpu-evidence-transfer-portable-v1",
        "prepared_at": datetime.now(UTC).isoformat(),
        "scope": SCOPE,
        "seed": SEED,
        "family_indices": list(INDICES),
        "families": 20,
        "questions": 80,
        "presentations": 240,
        "split": "transfer",
        "training_files_generated": False,
        "public_release_performed": False,
        "selection_policy": "Fixed before transfer model responses; never use this set for SFT, prompt or hyperparameter selection.",
        "paired_secondary_comparison": "Matched native base versus canonical seed17 SFT; additional seeds only if separately budgeted before evaluation.",
        "same_outer_prompt_and_question_templates_as_main": True,
        "source_formats": [
            {
                "family_index": index,
                "format_id": STYLES[position][0],
                "template_sha256": main_data.digest(
                    {"body": STYLES[position][1], "price": PRICE_FORMS[position], "count": COUNT_FORMS[position]}
                ),
            }
            for position, index in enumerate(INDICES)
        ],
        "case_set_sha256": main_data.digest(cases),
        "prompt_set_sha256": main_data.digest(prompts),
        "source_body_sha256": {key: row["sha256"] for key, row in sorted(source_index.items())},
        "original_main_generator_sha256": DEPENDENCIES["gpu_grounding_data.py"],
        "actual_main_generator_sha256": hashlib.sha256(Path(main_data.__file__).read_bytes()).hexdigest(),
        "sealed_transfer_generator_sha256": SEALED_TRANSFER_GENERATOR_SHA256,
        "sealed_manifest_sha256": SEALED_MANIFEST_SHA256,
        "byte_equality_with_sealed_export_verified": True,
        "sealed_files": SEALED_FILES,
        "compatibility_note": "The40b... original and6876... current main generators differ only in write_dataset manifest metadata; all transfer cases, prompts and gold are byte-checked against the original sealed export before writing.",
        "scoring_policy": "gpu-grounding-evaluation-v3",
        "limits": {
            "max_prompt_tokens": 4096,
            "max_generated_tokens": 2048,
            "native_reasoning_effort": "none",
            "model_calls_during_preparation": 0,
        },
        "symbolic_qa": qa,
        "semantic_review": {
            "method": "model_assisted_authorship_plus_root_model_assisted_cross_review_not_human",
            "sealed_cross_review_sha256": SEALED_CROSS_REVIEW_SHA256,
            "review_applies_to": "The byte-identical original sealed source records, questions and gold; portability code is separately checked.",
            "claim": "Owned controlled transfer only; no natural-source coverage claim.",
        },
        "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(destination.iterdir())
            if path.is_file()
        },
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(write_transfer(args.output_dir), indent=2) + "\n")


if __name__ == "__main__":
    main()
