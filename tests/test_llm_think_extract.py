"""Tests for llm-think-extract."""

import pytest

from llm_think_extract import (
    TextBlock,
    ThinkingBlock,
    ThinkingResult,
    extract_text,
    extract_thinking,
    extract_thinking_dicts,
    has_thinking,
    strip_thinking,
)


# ---------------------------------------------------------------------------
# Sample content structures
# ---------------------------------------------------------------------------

THINKING_BLOCK = {"type": "thinking", "thinking": "Let me reason step by step.", "signature": "sig_abc"}
TEXT_BLOCK = {"type": "text", "text": "The answer is 42."}
TOOL_USE_BLOCK = {"type": "tool_use", "id": "tu_001", "name": "search", "input": {"q": "x"}}

MIXED_CONTENT = [THINKING_BLOCK, TEXT_BLOCK]
CONTENT_WITH_TOOL = [THINKING_BLOCK, TEXT_BLOCK, TOOL_USE_BLOCK]


# ---------------------------------------------------------------------------
# ThinkingResult.from_content — basic parsing
# ---------------------------------------------------------------------------

def test_parses_thinking_block():
    result = ThinkingResult.from_content([THINKING_BLOCK])
    assert result.has_thinking
    assert result.thinking_count == 1
    assert result.thinking_blocks[0].thinking == "Let me reason step by step."

def test_parses_text_block():
    result = ThinkingResult.from_content([TEXT_BLOCK])
    assert result.text_count == 1
    assert result.text_blocks[0].text == "The answer is 42."

def test_parses_mixed_content():
    result = ThinkingResult.from_content(MIXED_CONTENT)
    assert result.has_thinking
    assert result.thinking_count == 1
    assert result.text_count == 1

def test_parses_tool_use_as_other():
    result = ThinkingResult.from_content(CONTENT_WITH_TOOL)
    assert len(result.other_blocks) == 1
    assert result.other_blocks[0]["type"] == "tool_use"

def test_empty_list():
    result = ThinkingResult.from_content([])
    assert not result.has_thinking
    assert result.text_count == 0

def test_none_content():
    result = ThinkingResult.from_content(None)
    assert not result.has_thinking

def test_string_content():
    result = ThinkingResult.from_content("Hello world")
    assert result.text_count == 1
    assert result.text == "Hello world"
    assert not result.has_thinking

def test_multiple_thinking_blocks():
    content = [
        {"type": "thinking", "thinking": "First thought."},
        {"type": "thinking", "thinking": "Second thought."},
        TEXT_BLOCK,
    ]
    result = ThinkingResult.from_content(content)
    assert result.thinking_count == 2
    assert "First thought." in result.thinking_text
    assert "Second thought." in result.thinking_text

def test_multiple_text_blocks():
    content = [
        {"type": "text", "text": "Part 1."},
        {"type": "text", "text": "Part 2."},
    ]
    result = ThinkingResult.from_content(content)
    assert result.text_count == 2
    assert "Part 1." in result.text
    assert "Part 2." in result.text

# ---------------------------------------------------------------------------
# ThinkingResult properties
# ---------------------------------------------------------------------------

def test_thinking_text_joined():
    content = [
        {"type": "thinking", "thinking": "Thought A."},
        {"type": "thinking", "thinking": "Thought B."},
    ]
    result = ThinkingResult.from_content(content)
    assert result.thinking_text == "Thought A.\nThought B."

def test_text_joined():
    content = [
        {"type": "text", "text": "Line 1."},
        {"type": "text", "text": "Line 2."},
    ]
    result = ThinkingResult.from_content(content)
    assert result.text == "Line 1.\nLine 2."

def test_has_thinking_false():
    result = ThinkingResult.from_content([TEXT_BLOCK])
    assert result.has_thinking is False

def test_thinking_count_zero():
    result = ThinkingResult.from_content([TEXT_BLOCK])
    assert result.thinking_count == 0

def test_total_thinking_chars():
    content = [{"type": "thinking", "thinking": "abc"}]
    result = ThinkingResult.from_content(content)
    assert result.total_thinking_chars == 3

def test_total_thinking_chars_multiple():
    content = [
        {"type": "thinking", "thinking": "abc"},
        {"type": "thinking", "thinking": "de"},
    ]
    result = ThinkingResult.from_content(content)
    assert result.total_thinking_chars == 5

# ---------------------------------------------------------------------------
# Round-tripping
# ---------------------------------------------------------------------------

def test_thinking_dicts_preserves_raw():
    result = ThinkingResult.from_content([THINKING_BLOCK])
    dicts = result.thinking_dicts()
    assert len(dicts) == 1
    assert dicts[0]["type"] == "thinking"
    assert dicts[0]["thinking"] == "Let me reason step by step."
    assert dicts[0]["signature"] == "sig_abc"

def test_thinking_block_to_dict():
    tb = ThinkingBlock(thinking="hello", signature="sig", raw={"type": "thinking", "thinking": "hello", "signature": "sig"})
    d = tb.to_dict()
    assert d["type"] == "thinking"
    assert d["signature"] == "sig"

def test_thinking_block_to_dict_no_signature():
    tb = ThinkingBlock(thinking="hello")
    d = tb.to_dict()
    assert d["type"] == "thinking"
    assert "signature" not in d

def test_all_dicts_order():
    content = [THINKING_BLOCK, TEXT_BLOCK, TOOL_USE_BLOCK]
    result = ThinkingResult.from_content(content)
    dicts = result.all_dicts()
    assert dicts[0]["type"] == "thinking"
    assert dicts[1]["type"] == "text"
    assert dicts[2]["type"] == "tool_use"

# ---------------------------------------------------------------------------
# extract_thinking
# ---------------------------------------------------------------------------

def test_extract_thinking_returns_list():
    texts = extract_thinking([THINKING_BLOCK])
    assert texts == ["Let me reason step by step."]

def test_extract_thinking_empty():
    assert extract_thinking([TEXT_BLOCK]) == []

def test_extract_thinking_multiple():
    content = [
        {"type": "thinking", "thinking": "A"},
        {"type": "thinking", "thinking": "B"},
    ]
    assert extract_thinking(content) == ["A", "B"]

def test_extract_thinking_from_string():
    assert extract_thinking("plain text") == []

# ---------------------------------------------------------------------------
# extract_text
# ---------------------------------------------------------------------------

def test_extract_text_returns_string():
    text = extract_text([TEXT_BLOCK])
    assert text == "The answer is 42."

def test_extract_text_excludes_thinking():
    text = extract_text(MIXED_CONTENT)
    assert "Let me reason" not in text
    assert "The answer is 42." in text

def test_extract_text_from_string():
    assert extract_text("plain text") == "plain text"

def test_extract_text_empty():
    assert extract_text([]) == ""

def test_extract_text_multiple_text_blocks():
    content = [
        {"type": "text", "text": "A"},
        {"type": "text", "text": "B"},
    ]
    result = extract_text(content)
    assert "A" in result and "B" in result

# ---------------------------------------------------------------------------
# has_thinking
# ---------------------------------------------------------------------------

def test_has_thinking_true():
    assert has_thinking([THINKING_BLOCK]) is True

def test_has_thinking_false():
    assert has_thinking([TEXT_BLOCK]) is False

def test_has_thinking_empty():
    assert has_thinking([]) is False

def test_has_thinking_string():
    assert has_thinking("just text") is False

# ---------------------------------------------------------------------------
# extract_thinking_dicts
# ---------------------------------------------------------------------------

def test_extract_thinking_dicts_returns_dicts():
    dicts = extract_thinking_dicts([THINKING_BLOCK])
    assert len(dicts) == 1
    assert dicts[0]["type"] == "thinking"

def test_extract_thinking_dicts_empty():
    assert extract_thinking_dicts([TEXT_BLOCK]) == []

# ---------------------------------------------------------------------------
# strip_thinking
# ---------------------------------------------------------------------------

def test_strip_thinking_removes_thinking_blocks():
    stripped = strip_thinking(MIXED_CONTENT)
    types = [b["type"] for b in stripped]
    assert "thinking" not in types
    assert "text" in types

def test_strip_thinking_preserves_text():
    stripped = strip_thinking([THINKING_BLOCK, TEXT_BLOCK])
    assert len(stripped) == 1
    assert stripped[0]["text"] == "The answer is 42."

def test_strip_thinking_preserves_tool_use():
    stripped = strip_thinking(CONTENT_WITH_TOOL)
    types = [b["type"] for b in stripped]
    assert "tool_use" in types
    assert "thinking" not in types

def test_strip_thinking_all_thinking():
    stripped = strip_thinking([THINKING_BLOCK])
    assert stripped == []

# ---------------------------------------------------------------------------
# ThinkingBlock + TextBlock dataclasses
# ---------------------------------------------------------------------------

def test_thinking_block_creation():
    tb = ThinkingBlock(thinking="hello", signature="s")
    assert tb.thinking == "hello"
    assert tb.signature == "s"

def test_text_block_creation():
    tb = TextBlock(text="world")
    assert tb.text == "world"

def test_text_block_to_dict():
    tb = TextBlock(text="hello", raw={"type": "text", "text": "hello"})
    assert tb.to_dict() == {"type": "text", "text": "hello"}

def test_text_block_to_dict_no_raw():
    tb = TextBlock(text="hello")
    assert tb.to_dict() == {"type": "text", "text": "hello"}

# ---------------------------------------------------------------------------
# SDK-style object input
# ---------------------------------------------------------------------------

class FakeThinkingBlock:
    type = "thinking"
    thinking = "SDK thinking text"
    signature = "sdk_sig"

class FakeTextBlock:
    type = "text"
    text = "SDK text"

def test_sdk_style_thinking_block():
    content = [FakeThinkingBlock()]
    result = ThinkingResult.from_content(content)
    assert result.thinking_count == 1
    assert result.thinking_text == "SDK thinking text"

def test_sdk_style_text_block():
    content = [FakeTextBlock()]
    result = ThinkingResult.from_content(content)
    assert result.text == "SDK text"

def test_sdk_style_response_object():
    class FakeResponse:
        content = [{"type": "thinking", "thinking": "deep thought"}, {"type": "text", "text": "result"}]
    result = ThinkingResult.from_content(FakeResponse())
    assert result.has_thinking
    assert result.text == "result"
