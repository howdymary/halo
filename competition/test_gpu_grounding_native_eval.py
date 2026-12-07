"""Development inputs preserve the question and cannot enter the final-test path."""

import json
import unittest

from competition.gpu_grounding_native_eval import render_development_prompt


class RecordingTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return json.dumps(messages)


class NativeDevelopmentInputsTests(unittest.TestCase):
    def test_keeps_the_entire_prompt_only_conversation(self):
        messages = [
            {"role": "system", "content": "Only evidence may support the answer."},
            {"role": "user", "content": "What is the GPU price in this source packet?"},
        ]
        tokenizer = RecordingTokenizer()
        row = {"split": "development", "messages": messages, "native_reasoning_effort": "none"}
        rendered = render_development_prompt(tokenizer, row, "mini")
        self.assertEqual(json.loads(rendered), messages)
        self.assertEqual(tokenizer.messages[-1]["content"], messages[-1]["content"])
        self.assertEqual(tokenizer.kwargs["reasoning_effort"], "none")
        self.assertTrue(tokenizer.kwargs["add_generation_prompt"])

    def test_rejects_final_test_and_gold_ended_conversations(self):
        tokenizer = RecordingTokenizer()
        for row in (
            {"split": "test", "messages": [{"role": "user", "content": "q"}]},
            {"split": "development", "messages": [{"role": "assistant", "content": "gold"}]},
            {"split": "development", "messages": [{"role": "user", "content": "q"}]},
            {
                "split": "development",
                "messages": [{"role": "user", "content": "q"}],
                "native_reasoning_effort": "high",
            },
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                render_development_prompt(tokenizer, row, "mini")


if __name__ == "__main__":
    unittest.main()
