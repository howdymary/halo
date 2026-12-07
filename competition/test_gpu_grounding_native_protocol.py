"""Protocol failures stay invalid even when their text contains plausible JSON."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.gpu_grounding_native_protocol import (
    content_token_counts,
    extract_final,
    require_completion_label_span,
    within_persistent_root,
)


class NativeProtocolTests(unittest.TestCase):
    def test_completion_mask_rejects_a_single_unmasked_source_token(self):
        tokens = [11, 12, 91, 92, 3, 5]
        require_completion_label_span(tokens, [-100, -100, 91, 92, 3, 5], [91, 92], {3, 5})
        with self.assertRaisesRegex(ValueError, "source/system/user"):
            require_completion_label_span(tokens, [11, -100, 91, 92, 3, 5], [91, 92], {3, 5})
        with self.assertRaisesRegex(ValueError, "dropped or changed"):
            require_completion_label_span(tokens, [-100, -100, 91, -100, 3, 5], [91, 92], {3, 5})
        require_completion_label_span([11, 4, 91, 92, 3, 5], [-100, 4, 91, 92, 3, 5], [91, 92], {3, 5}, [4])

    def test_only_the_exact_contiguous_assistant_header_is_owned(self):
        # Two ordinary word IDs in the header must not grant permission to
        # supervise the same IDs when they occur earlier in the user prompt.
        tokens = [71, 8, 72, 81, 71, 82, 72, 83, 91, 92, 5]
        header = [81, 71, 82, 72, 83]
        labels = [-100, -100, -100, *header, 91, 92, 5]
        self.assertEqual(require_completion_label_span(tokens, labels, [91, 92], {5}, header), (8, 10))
        labels[0] = tokens[0]
        with self.assertRaisesRegex(ValueError, "source/system/user"):
            require_completion_label_span(tokens, labels, [91, 92], {5}, header)

    def test_volume_symlink_roots_are_compared_physically(self):
        with TemporaryDirectory() as directory:
            physical = Path(directory) / "volume"
            physical.mkdir()
            mount = Path(directory) / "mounted-volume"
            mount.symlink_to(physical, target_is_directory=True)
            self.assertTrue(within_persistent_root(mount / "run", mount))
            self.assertTrue(within_persistent_root(physical / "run", mount))
            self.assertFalse(within_persistent_root(mount / ".." / "escape", mount))
            self.assertFalse(within_persistent_root(Path(directory) / "escape", mount))

    def test_mini_separates_thinking_and_final(self):
        raw = (
            '<|message_model|><|content_thinking|>reason {"wrong":1}<|end_message|>'
            '<|message_model|><|content_text|>{"decision":"answer"}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        parsed = extract_final("mini", raw)
        self.assertEqual(parsed["response"], '{"decision":"answer"}')
        self.assertEqual(parsed["reasoning_text"], 'reason {"wrong":1}')
        self.assertTrue(parsed["protocol_valid"])

    def test_mini_does_not_rescue_truncated_or_duplicated_final(self):
        final = '<|message_model|><|content_text|>{"decision":"answer"}<|end_message|>'
        for raw in (final, final + final + "<|content_model_end_sampling|>", "```json\n{}\n```"):
            with self.subTest(raw=raw):
                self.assertFalse(extract_final("mini", raw)["protocol_valid"])
                self.assertIsNone(extract_final("mini", raw)["response"])

    def test_gptoss_requires_the_prefilled_final_to_terminate(self):
        self.assertEqual(extract_final("gptoss", "{}<|return|>")["response"], "{}")
        self.assertFalse(extract_final("gptoss", "{}")["protocol_valid"])
        self.assertFalse(extract_final("gptoss", "<|channel|>analysis{}<|return|>")["protocol_valid"])

    def test_token_counts_exclude_native_boundaries(self):
        markers = {
            "<|message_model|>": 1,
            "<|content_thinking|>": 2,
            "<|end_message|>": 3,
            "<|content_text|>": 4,
            "<|content_model_end_sampling|>": 5,
        }
        ids = [1, 2, 90, 91, 3, 1, 4, 92, 3, 5]
        self.assertEqual(content_token_counts("mini", ids, markers), {"reasoning_tokens": 2, "final_tokens": 1})


if __name__ == "__main__":
    unittest.main()
