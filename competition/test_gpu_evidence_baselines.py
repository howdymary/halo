"""Small owned text fixtures, with hand-specified expectations and no final test data."""

import copy
import json
import unittest

from competition.gpu_evidence_baselines import (
    choose_training_demos,
    fewshot_prompts,
    parse_rendered,
    predict_always_abstain,
    predict_answer_all,
    predict_rules,
)


def source(source_id="one", price="16.00", unit="instance-hour", effective="2026-12-01T12:00:00Z",
           verified="2026-12-01T13:00:00Z", style=0, provider="Example Cloud"):
    identity = f"{provider}; 8 H100-80GB GPUs per instance; region us-east; contract spot."
    amount = f"USD {price} per {unit}"
    clocks = f"Quote effective: {effective}. Published: 2026-12-01T11:00:00Z. First verified available: {verified}."
    bodies = (f"Fictional record {source_id}. {identity} Advertised quote: {amount}. {clocks}",
              f"{clocks}\nFictional catalog entry {source_id}: {identity}\nThe listed amount is {amount}.",
              f"Fictional quote notice {source_id}: {amount}. Scope: {identity}\n{clocks}")
    return source_id, bodies[style]


def messages(records, question):
    return [{"role": "system", "content": "Use the supplied evidence."}, {"role": "user", "content":
        "Attention metadata: like_count=10.\n\n" + "\n\n".join(f"[{key}]\n{body}" for key, body in records)
        + "\n\nQuestion: " + question}]


PRICE_QUESTION = "As of 2026-12-02T12:00:00Z, what is the latest eligible advertised usd_per_gpu_hour for Example Cloud, H100-80GB, us-east, spot?"


class RulesTests(unittest.TestCase):
    def test_three_renderings_use_literal_sources_and_explicit_unit_conversion(self):
        for style in range(3):
            record = source(style=style)
            result = predict_rules(messages([record], PRICE_QUESTION))
            self.assertEqual(result["answer"], {"usd_per_gpu_hour": "2.00"})
            self.assertEqual(result["citations"], [{"source_id": "one", "quote": record[1]}])

    def test_future_verified_newer_price_cannot_replace_eligible_old_quote(self):
        records = [source("new", "9.00", "GPU-hour", effective="2026-12-02T10:00:00Z",
                          verified="2026-12-03T10:00:00Z"), source()]
        result = predict_rules(messages(records, PRICE_QUESTION))
        self.assertEqual(result["answer"]["usd_per_gpu_hour"], "2.00")
        self.assertEqual(result["citations"][0]["source_id"], "one")
        self.assertEqual(predict_answer_all(messages(records, PRICE_QUESTION))["answer"]["usd_per_gpu_hour"], "9.00")

    def test_absence_scope_and_single_source_time_have_distinct_proof(self):
        records = [source()]
        gap = PRICE_QUESTION.replace("us-east, spot", "us-east, on-demand")
        result = predict_rules(messages(records, gap))
        self.assertEqual(result["decision"], "insufficient_evidence")
        self.assertEqual(result["reason_code"], "contract_not_stated")
        self.assertEqual(result["citations"], [])
        question = "Using only quote one, what usd_per_gpu_hour was verified available by 2026-12-01T12:30:00Z? Do not substitute an older or another provider's quote."
        result = predict_rules(messages(records, question))
        self.assertEqual(result["reason_code"], "not_verified_at_cutoff")
        self.assertEqual(len(result["citations"]), 1)

    def test_equal_effective_conflict_requires_both_values(self):
        records = [source("one"), source("two", "24.00", style=2)]
        result = predict_rules(messages(records, PRICE_QUESTION))
        self.assertEqual(result["reason_code"], "conflicting_sources")
        self.assertEqual({row["source_id"] for row in result["citations"]}, {"one", "two"})
        self.assertEqual(predict_always_abstain(messages(records, PRICE_QUESTION))["answer"], None)

    def test_attention_has_no_effect_and_parser_does_not_accept_unseen_grammar(self):
        packet = messages([source()], PRICE_QUESTION)
        changed = copy.deepcopy(packet)
        changed[-1]["content"] = changed[-1]["content"].replace("like_count=10", "like_count=100000")
        self.assertEqual(predict_rules(packet), predict_rules(changed))
        changed[-1]["content"] = changed[-1]["content"].replace("USD 16.00", "price unavailable")
        with self.assertRaises(ValueError):
            parse_rendered(changed)

    def test_fewshot_uses_two_training_examples_without_changing_user_packet(self):
        temporal = messages([source("new", "9.00", "GPU-hour", effective="2026-12-02T10:00:00Z",
                                    verified="2026-12-03T10:00:00Z"), source()], PRICE_QUESTION)
        conflict = messages([source("one"), source("two", "24.00")], PRICE_QUESTION)
        training = []
        for index, packet in enumerate((temporal, conflict)):
            training.append({"case_id": f"training-{index}", "presentation_id": f"training-{index}--absent",
                             "split": "train", "cue_id": "absent", "messages": packet + [
                                 {"role": "assistant", "content": json.dumps(predict_rules(packet))}]})
        demos = choose_training_demos(training)
        development = [{"case_id": "dev", "presentation_id": "dev--low", "split": "development",
                        "messages": messages([source()], PRICE_QUESTION)}]
        before = copy.deepcopy(development)
        result = fewshot_prompts(development, demos)
        self.assertEqual(development, before)
        self.assertEqual(result[0]["messages"][-1], before[0]["messages"][-1])
        self.assertIn("Example 1 input packet", result[0]["messages"][0]["content"])
        self.assertIn("Example 2 completed response", result[0]["messages"][0]["content"])
        self.assertNotIn("<|", result[0]["messages"][0]["content"])
        development[0]["split"] = "test"
        with self.assertRaises(ValueError):
            fewshot_prompts(development, demos)


if __name__ == "__main__":
    unittest.main()
