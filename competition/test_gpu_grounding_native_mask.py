"""CPU regression with the pinned cached native tokenizers; no model weights load."""

import json
import unittest
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from competition.gpu_grounding_native_protocol import require_completion_label_span
from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

TEMPLATE = Path(__file__).resolve().parents[1] / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
PINNED = (
    ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee", False),
    ("thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", True),
)


def locate_once(sequence, pattern):
    matches = [
        index for index in range(len(sequence) - len(pattern) + 1) if sequence[index : index + len(pattern)] == pattern
    ]
    if len(matches) != 1:
        raise AssertionError("Expected one independently located native token span")
    return matches[0]


class NativeMaskTests(unittest.TestCase):
    def test_native_assistant_headers_train_but_source_and_analysis_do_not(self):
        for model, revision, packed in PINNED:
            with self.subTest(model=model):
                tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
                config = AutoConfig.from_pretrained(model, revision=revision, local_files_only=True)
                tokenizer.padding_side = "right"
                if packed:
                    tokenizer.pad_token = "<|endoftext|>"
                    marker = "<|message_model|>"
                else:
                    tokenizer.chat_template = TEMPLATE.read_text()
                    marker = "<|start|>assistant<|channel|>final<|message|>"
                    if tokenizer.pad_token_id is None:
                        tokenizer.pad_token = tokenizer.eos_token
                source = "SOURCE_SENTINEL is cobalt."
                answer = json.dumps(
                    {
                        "decision": "answer",
                        "answer": {"color": "cobalt"},
                        "citations": [],
                        "reason_code": None,
                        "missing_fields": [],
                    },
                    separators=(",", ":"),
                )
                row = {
                    "native_reasoning_effort": "none",
                    "messages": [
                        {"role": "system", "content": "Use the supplied record only."},
                        {"role": "user", "content": source},
                        {"role": "assistant", "content": answer},
                    ],
                }
                eos = resolve_eos_token_ids(tokenizer, config)
                encoded = tokenize_training_row(
                    row,
                    tokenizer,
                    eos,
                    conversation_field="messages",
                    reasoning_effort_field="native_reasoning_effort" if packed else None,
                )
                if packed:
                    encoded["seq_lengths"] = [len(encoded["input_ids"])]
                cls = DataCollatorForCompletionOnlyLMWithPacking if packed else DataCollatorForCompletionOnlyLM
                labels = cls(marker, tokenizer=tokenizer, eos_token_ids=eos)([encoded])["labels"][0].tolist()
                header = tokenize_response_template(marker, tokenizer)
                closing = set(eos)
                if packed:
                    header += tokenizer("<|content_text|>", add_special_tokens=False)["input_ids"]
                    closing.add(tokenizer.convert_tokens_to_ids("<|end_message|>"))
                target = tokenizer(answer, add_special_tokens=False)["input_ids"]
                start, end = require_completion_label_span(encoded["input_ids"], labels, target, closing, header)
                self.assertEqual(encoded["input_ids"][start - len(header) : start], header)
                self.assertTrue(all(label == -100 for label in labels[: start - len(header)]))
                self.assertEqual(
                    json.loads(tokenizer.decode(labels[start:end], skip_special_tokens=False)), json.loads(answer)
                )
                source_index = locate_once(
                    encoded["input_ids"], tokenizer(source, add_special_tokens=False)["input_ids"]
                )
                corrupted = labels.copy()
                corrupted[source_index] = encoded["input_ids"][source_index]
                with self.assertRaisesRegex(ValueError, "source/system/user"):
                    require_completion_label_span(encoded["input_ids"], corrupted, target, closing, header)
                if not packed:
                    analysis = tokenizer(
                        "<|start|>assistant<|channel|>analysis<|message|><|end|>", add_special_tokens=False
                    )["input_ids"]
                    index = locate_once(encoded["input_ids"], analysis)
                    corrupted = labels.copy()
                    corrupted[index] = encoded["input_ids"][index]
                    with self.assertRaisesRegex(ValueError, "source/system/user"):
                        require_completion_label_span(encoded["input_ids"], corrupted, target, closing, header)


if __name__ == "__main__":
    unittest.main()
