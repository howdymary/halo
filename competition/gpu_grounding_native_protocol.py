"""Strict native final-channel extraction; never repair or search for JSON."""

import re
from pathlib import Path

INKLING_SOURCE = (
    "https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/"
    "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/chat_template.jinja"
)
MINI_REASONING_FIELD = "native_reasoning_effort"
MINI_REASONING_EFFORT = "none"
INKLING_SEGMENT = re.compile(
    r"<\|message_model\|>(<\|content_thinking\|>|<\|content_text\|>)"
    r"((?:(?!<\|).)*)<\|end_message\|>",
    re.DOTALL,
)


def within_persistent_root(candidate: Path, root: Path) -> bool:
    """Compare physical paths on both sides: Modal volume mounts can be symlinks."""
    return (
        candidate.is_absolute() and ".." not in candidate.parts and candidate.resolve().is_relative_to(root.resolve())
    )


def mini_render_kwargs(row: dict) -> dict:
    """Require the preregistered compact native hint; it does not guarantee compliance."""
    if row.get(MINI_REASONING_FIELD) != MINI_REASONING_EFFORT:
        raise ValueError("Mini requires fixed native_reasoning_effort='none' metadata in every presentation")
    return {"reasoning_effort": MINI_REASONING_EFFORT}


def require_completion_label_span(
    input_ids: list[int],
    labels: list[int],
    answer_ids: list[int],
    closing_ids: set[int],
    opening_ids: list[int] | None = None,
) -> tuple[int, int]:
    """Verify exact assistant-header/payload ownership and return the gold payload span."""
    starts = [
        index
        for index in range(len(input_ids) - len(answer_ids) + 1)
        if input_ids[index : index + len(answer_ids)] == answer_ids
    ]
    if not answer_ids or len(starts) != 1 or len(input_ids) != len(labels):
        raise ValueError("Cannot locate one unique complete answer span in the native row")
    start, end = starts[0], starts[0] + len(answer_ids)
    opening_ids = opening_ids or []
    allowed_start = start - len(opening_ids)
    if allowed_start < 0 or input_ids[allowed_start:start] != opening_ids:
        raise ValueError("The exact declared assistant header does not precede the gold payload")
    if not input_ids[end:] or any(token not in closing_ids for token in input_ids[end:]):
        raise ValueError("Unexpected text after the complete assistant target")
    for index, (token, label) in enumerate(zip(input_ids, labels, strict=True)):
        if start <= index < end:
            if label != token:
                raise ValueError("The completion mask dropped or changed a gold answer token")
        elif index < allowed_start and label != -100:
            raise ValueError("The completion mask supervises a source/system/user token")
        elif allowed_start <= index < start and label != token:
            raise ValueError("The completion mask dropped or changed the declared assistant header")
        elif index >= end and label not in (-100, token):
            raise ValueError("The completion mask changed a native closing token")
    return start, end


def extract_final(family: str, raw_text: str) -> dict:
    """Only complete native messages yield final text; invalid text stays in raw logs.

    GPT-OSS evaluation uses the same multiturn template as its SFT recipe,
    which prefills an empty analysis channel and opens the final channel.
    Mini emits its own role/content headers, including any thinking messages.
    """
    text = raw_text.strip()
    if text.endswith("<|endoftext|>"):
        text = text.removesuffix("<|endoftext|>").rstrip()
    failure = {"response": None, "reasoning_text": None, "protocol_valid": False}
    if family == "gptoss":
        if not text.endswith("<|return|>"):
            return {**failure, "protocol_error": "missing_final_terminator"}
        final = text.removesuffix("<|return|>")
        if "<|" in final:
            return {**failure, "protocol_error": "unexpected_channel_or_special_token"}
        return {"response": final, "reasoning_text": "", "protocol_valid": True, "protocol_error": None}
    if family != "mini":
        raise ValueError("Unknown native protocol")
    terminal = "<|content_model_end_sampling|>"
    if not text.endswith(terminal):
        return {**failure, "protocol_error": "missing_sampling_terminator"}
    body = text.removesuffix(terminal)
    segments = list(INKLING_SEGMENT.finditer(body))
    if not segments or "".join(match.group() for match in segments) != body:
        return {**failure, "protocol_error": "malformed_assistant_messages"}
    kinds = [match.group(1) for match in segments]
    if kinds[-1] != "<|content_text|>" or kinds.count("<|content_text|>") != 1:
        return {**failure, "protocol_error": "missing_or_multiple_final_messages"}
    return {
        "response": segments[-1].group(2),
        "reasoning_text": "\n".join(match.group(2) for match in segments[:-1]),
        "protocol_valid": True,
        "protocol_error": None,
    }


def content_token_counts(family: str, token_ids: list[int], marker_ids: dict[str, int]) -> dict:
    """Count actual generated content IDs, excluding role/channel/stop markers."""
    if family == "gptoss":
        terminal = marker_ids["<|return|>"]
        count = token_ids.index(terminal) if terminal in token_ids else len(token_ids)
        return {"reasoning_tokens": 0, "final_tokens": count}
    if family != "mini":
        raise ValueError("Unknown native protocol")
    state = None
    reasoning = final = 0
    specials = set(marker_ids.values())
    for token in token_ids:
        if token == marker_ids["<|content_thinking|>"]:
            state = "reasoning"
        elif token == marker_ids["<|content_text|>"]:
            state = "final"
        elif token == marker_ids["<|end_message|>"]:
            state = None
        elif token not in specials:
            reasoning += state == "reasoning"
            final += state == "final"
    return {"reasoning_tokens": reasoning, "final_tokens": final}
