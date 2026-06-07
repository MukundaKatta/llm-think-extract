"""Tests for llm-think-extract.

Uses the standard-library ``unittest`` framework only (no third-party
dependencies). Run with::

    python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

# Make the src-layout package importable when the project is not installed
# (e.g. running ``python3 -m unittest discover -s tests`` from a checkout).
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from llm_think_extract import (  # noqa: E402  (path bootstrap must precede import)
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

THINKING_BLOCK = {
    "type": "thinking",
    "thinking": "Let me reason step by step.",
    "signature": "sig_abc",
}
TEXT_BLOCK = {"type": "text", "text": "The answer is 42."}
TOOL_USE_BLOCK = {"type": "tool_use", "id": "tu_001", "name": "search", "input": {"q": "x"}}

MIXED_CONTENT = [THINKING_BLOCK, TEXT_BLOCK]
CONTENT_WITH_TOOL = [THINKING_BLOCK, TEXT_BLOCK, TOOL_USE_BLOCK]


# ---------------------------------------------------------------------------
# ThinkingResult.from_content — basic parsing
# ---------------------------------------------------------------------------

class TestFromContent(unittest.TestCase):
    def test_parses_thinking_block(self):
        result = ThinkingResult.from_content([THINKING_BLOCK])
        self.assertTrue(result.has_thinking)
        self.assertEqual(result.thinking_count, 1)
        self.assertEqual(
            result.thinking_blocks[0].thinking, "Let me reason step by step."
        )

    def test_parses_text_block(self):
        result = ThinkingResult.from_content([TEXT_BLOCK])
        self.assertEqual(result.text_count, 1)
        self.assertEqual(result.text_blocks[0].text, "The answer is 42.")

    def test_parses_mixed_content(self):
        result = ThinkingResult.from_content(MIXED_CONTENT)
        self.assertTrue(result.has_thinking)
        self.assertEqual(result.thinking_count, 1)
        self.assertEqual(result.text_count, 1)

    def test_parses_tool_use_as_other(self):
        result = ThinkingResult.from_content(CONTENT_WITH_TOOL)
        self.assertEqual(len(result.other_blocks), 1)
        self.assertEqual(result.other_blocks[0]["type"], "tool_use")

    def test_empty_list(self):
        result = ThinkingResult.from_content([])
        self.assertFalse(result.has_thinking)
        self.assertEqual(result.text_count, 0)

    def test_none_content(self):
        result = ThinkingResult.from_content(None)
        self.assertFalse(result.has_thinking)

    def test_string_content(self):
        result = ThinkingResult.from_content("Hello world")
        self.assertEqual(result.text_count, 1)
        self.assertEqual(result.text, "Hello world")
        self.assertFalse(result.has_thinking)

    def test_unknown_object_returns_empty(self):
        # An object with no .content attribute and not a list/str/None.
        result = ThinkingResult.from_content(12345)
        self.assertFalse(result.has_thinking)
        self.assertEqual(result.text_count, 0)
        self.assertEqual(result.other_blocks, [])

    def test_multiple_thinking_blocks(self):
        content = [
            {"type": "thinking", "thinking": "First thought."},
            {"type": "thinking", "thinking": "Second thought."},
            TEXT_BLOCK,
        ]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.thinking_count, 2)
        self.assertIn("First thought.", result.thinking_text)
        self.assertIn("Second thought.", result.thinking_text)

    def test_multiple_text_blocks(self):
        content = [
            {"type": "text", "text": "Part 1."},
            {"type": "text", "text": "Part 2."},
        ]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.text_count, 2)
        self.assertIn("Part 1.", result.text)
        self.assertIn("Part 2.", result.text)

    def test_redacted_thinking_is_other(self):
        # Anthropic returns redacted_thinking blocks that have no readable text;
        # they should be classified as "other", not as thinking.
        content = [{"type": "redacted_thinking", "data": "encrypted"}]
        result = ThinkingResult.from_content(content)
        self.assertFalse(result.has_thinking)
        self.assertEqual(len(result.other_blocks), 1)
        self.assertEqual(result.other_blocks[0]["type"], "redacted_thinking")

    def test_block_without_type(self):
        # A block missing a "type" key should fall into other_blocks safely.
        content = [{"text": "no type field"}]
        result = ThinkingResult.from_content(content)
        self.assertFalse(result.has_thinking)
        self.assertEqual(result.text_count, 0)
        self.assertEqual(len(result.other_blocks), 1)


# ---------------------------------------------------------------------------
# ThinkingResult properties
# ---------------------------------------------------------------------------

class TestProperties(unittest.TestCase):
    def test_thinking_text_joined(self):
        content = [
            {"type": "thinking", "thinking": "Thought A."},
            {"type": "thinking", "thinking": "Thought B."},
        ]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.thinking_text, "Thought A.\nThought B.")

    def test_text_joined(self):
        content = [
            {"type": "text", "text": "Line 1."},
            {"type": "text", "text": "Line 2."},
        ]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.text, "Line 1.\nLine 2.")

    def test_has_thinking_false(self):
        result = ThinkingResult.from_content([TEXT_BLOCK])
        self.assertFalse(result.has_thinking)

    def test_thinking_count_zero(self):
        result = ThinkingResult.from_content([TEXT_BLOCK])
        self.assertEqual(result.thinking_count, 0)

    def test_total_thinking_chars(self):
        content = [{"type": "thinking", "thinking": "abc"}]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.total_thinking_chars, 3)

    def test_total_thinking_chars_multiple(self):
        content = [
            {"type": "thinking", "thinking": "abc"},
            {"type": "thinking", "thinking": "de"},
        ]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.total_thinking_chars, 5)

    def test_thinking_blocks_texts(self):
        content = [
            {"type": "thinking", "thinking": "x"},
            {"type": "thinking", "thinking": "y"},
        ]
        result = ThinkingResult.from_content(content)
        self.assertEqual(result.thinking_blocks_texts(), ["x", "y"])


# ---------------------------------------------------------------------------
# Round-tripping
# ---------------------------------------------------------------------------

class TestRoundTrip(unittest.TestCase):
    def test_thinking_dicts_preserves_raw(self):
        result = ThinkingResult.from_content([THINKING_BLOCK])
        dicts = result.thinking_dicts()
        self.assertEqual(len(dicts), 1)
        self.assertEqual(dicts[0]["type"], "thinking")
        self.assertEqual(dicts[0]["thinking"], "Let me reason step by step.")
        self.assertEqual(dicts[0]["signature"], "sig_abc")

    def test_thinking_dicts_returns_copy(self):
        # Mutating a returned dict must not corrupt the parsed result.
        result = ThinkingResult.from_content([THINKING_BLOCK])
        dicts = result.thinking_dicts()
        dicts[0]["thinking"] = "mutated"
        self.assertEqual(
            result.thinking_blocks[0].thinking, "Let me reason step by step."
        )

    def test_thinking_block_to_dict(self):
        tb = ThinkingBlock(
            thinking="hello",
            signature="sig",
            raw={"type": "thinking", "thinking": "hello", "signature": "sig"},
        )
        d = tb.to_dict()
        self.assertEqual(d["type"], "thinking")
        self.assertEqual(d["signature"], "sig")

    def test_thinking_block_to_dict_no_signature(self):
        tb = ThinkingBlock(thinking="hello")
        d = tb.to_dict()
        self.assertEqual(d["type"], "thinking")
        self.assertNotIn("signature", d)

    def test_all_dicts_order(self):
        content = [THINKING_BLOCK, TEXT_BLOCK, TOOL_USE_BLOCK]
        result = ThinkingResult.from_content(content)
        dicts = result.all_dicts()
        self.assertEqual(dicts[0]["type"], "thinking")
        self.assertEqual(dicts[1]["type"], "text")
        self.assertEqual(dicts[2]["type"], "tool_use")


# ---------------------------------------------------------------------------
# extract_thinking
# ---------------------------------------------------------------------------

class TestExtractThinking(unittest.TestCase):
    def test_returns_list(self):
        texts = extract_thinking([THINKING_BLOCK])
        self.assertEqual(texts, ["Let me reason step by step."])

    def test_empty(self):
        self.assertEqual(extract_thinking([TEXT_BLOCK]), [])

    def test_multiple(self):
        content = [
            {"type": "thinking", "thinking": "A"},
            {"type": "thinking", "thinking": "B"},
        ]
        self.assertEqual(extract_thinking(content), ["A", "B"])

    def test_from_string(self):
        self.assertEqual(extract_thinking("plain text"), [])


# ---------------------------------------------------------------------------
# extract_text
# ---------------------------------------------------------------------------

class TestExtractText(unittest.TestCase):
    def test_returns_string(self):
        self.assertEqual(extract_text([TEXT_BLOCK]), "The answer is 42.")

    def test_excludes_thinking(self):
        text = extract_text(MIXED_CONTENT)
        self.assertNotIn("Let me reason", text)
        self.assertIn("The answer is 42.", text)

    def test_from_string(self):
        self.assertEqual(extract_text("plain text"), "plain text")

    def test_empty(self):
        self.assertEqual(extract_text([]), "")

    def test_multiple_text_blocks(self):
        content = [
            {"type": "text", "text": "A"},
            {"type": "text", "text": "B"},
        ]
        result = extract_text(content)
        self.assertIn("A", result)
        self.assertIn("B", result)


# ---------------------------------------------------------------------------
# has_thinking
# ---------------------------------------------------------------------------

class TestHasThinking(unittest.TestCase):
    def test_true(self):
        self.assertTrue(has_thinking([THINKING_BLOCK]))

    def test_false(self):
        self.assertFalse(has_thinking([TEXT_BLOCK]))

    def test_empty(self):
        self.assertFalse(has_thinking([]))

    def test_string(self):
        self.assertFalse(has_thinking("just text"))


# ---------------------------------------------------------------------------
# extract_thinking_dicts
# ---------------------------------------------------------------------------

class TestExtractThinkingDicts(unittest.TestCase):
    def test_returns_dicts(self):
        dicts = extract_thinking_dicts([THINKING_BLOCK])
        self.assertEqual(len(dicts), 1)
        self.assertEqual(dicts[0]["type"], "thinking")

    def test_empty(self):
        self.assertEqual(extract_thinking_dicts([TEXT_BLOCK]), [])


# ---------------------------------------------------------------------------
# strip_thinking
# ---------------------------------------------------------------------------

class TestStripThinking(unittest.TestCase):
    def test_removes_thinking_blocks(self):
        stripped = strip_thinking(MIXED_CONTENT)
        types = [b["type"] for b in stripped]
        self.assertNotIn("thinking", types)
        self.assertIn("text", types)

    def test_preserves_text(self):
        stripped = strip_thinking([THINKING_BLOCK, TEXT_BLOCK])
        self.assertEqual(len(stripped), 1)
        self.assertEqual(stripped[0]["text"], "The answer is 42.")

    def test_preserves_tool_use(self):
        stripped = strip_thinking(CONTENT_WITH_TOOL)
        types = [b["type"] for b in stripped]
        self.assertIn("tool_use", types)
        self.assertNotIn("thinking", types)

    def test_all_thinking(self):
        stripped = strip_thinking([THINKING_BLOCK])
        self.assertEqual(stripped, [])

    def test_preserves_original_order(self):
        # Regression test: text and tool_use blocks must keep their relative
        # order after stripping thinking, otherwise round-tripping back to the
        # API can reorder content.
        content = [
            {"type": "text", "text": "A"},
            {"type": "thinking", "thinking": "hmm"},
            {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
            {"type": "text", "text": "B"},
        ]
        stripped = strip_thinking(content)
        self.assertEqual(
            [b["type"] for b in stripped], ["text", "tool_use", "text"]
        )
        self.assertEqual(stripped[0]["text"], "A")
        self.assertEqual(stripped[2]["text"], "B")


# ---------------------------------------------------------------------------
# ThinkingBlock + TextBlock dataclasses
# ---------------------------------------------------------------------------

class TestDataclasses(unittest.TestCase):
    def test_thinking_block_creation(self):
        tb = ThinkingBlock(thinking="hello", signature="s")
        self.assertEqual(tb.thinking, "hello")
        self.assertEqual(tb.signature, "s")

    def test_text_block_creation(self):
        tb = TextBlock(text="world")
        self.assertEqual(tb.text, "world")

    def test_text_block_to_dict(self):
        tb = TextBlock(text="hello", raw={"type": "text", "text": "hello"})
        self.assertEqual(tb.to_dict(), {"type": "text", "text": "hello"})

    def test_text_block_to_dict_no_raw(self):
        tb = TextBlock(text="hello")
        self.assertEqual(tb.to_dict(), {"type": "text", "text": "hello"})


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


class TestSDKObjects(unittest.TestCase):
    def test_thinking_block(self):
        result = ThinkingResult.from_content([FakeThinkingBlock()])
        self.assertEqual(result.thinking_count, 1)
        self.assertEqual(result.thinking_text, "SDK thinking text")

    def test_text_block(self):
        result = ThinkingResult.from_content([FakeTextBlock()])
        self.assertEqual(result.text, "SDK text")

    def test_response_object(self):
        class FakeResponse:
            content = [
                {"type": "thinking", "thinking": "deep thought"},
                {"type": "text", "text": "result"},
            ]

        result = ThinkingResult.from_content(FakeResponse())
        self.assertTrue(result.has_thinking)
        self.assertEqual(result.text, "result")


if __name__ == "__main__":
    unittest.main()
