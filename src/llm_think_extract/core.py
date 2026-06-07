"""Extract thinking blocks from Anthropic extended-thinking responses.

Handles Anthropic content block lists (type="thinking", type="text", type="tool_use").
Supports round-tripping: extracted blocks can be passed back as assistant content
in follow-up turns.

Zero dependencies — standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ThinkingBlock:
    """A single thinking block from an Anthropic extended-thinking response.

    Attributes:
        thinking: the thinking text content.
        signature: opaque signature returned by Anthropic (required for round-trip).
        raw: the original block dict, for passing back to the API unchanged.
    """

    thinking: str
    signature: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the block dict suitable for passing back to the API."""
        if self.raw:
            return dict(self.raw)
        result: dict[str, Any] = {"type": "thinking", "thinking": self.thinking}
        if self.signature:
            result["signature"] = self.signature
        return result


@dataclass
class TextBlock:
    """A plain text block from an Anthropic response."""

    text: str
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        if self.raw:
            return dict(self.raw)
        return {"type": "text", "text": self.text}


@dataclass
class ThinkingResult:
    """Parsed result of extracting thinking and text blocks from response content.

    Attributes:
        thinking_blocks: list of ThinkingBlock in order.
        text_blocks: list of TextBlock (non-thinking, non-tool_use) in order.
        other_blocks: list of other block dicts (tool_use, etc.) in order.
    """

    thinking_blocks: list[ThinkingBlock]
    text_blocks: list[TextBlock]
    other_blocks: list[dict[str, Any]]

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def has_thinking(self) -> bool:
        """True if any thinking blocks were found."""
        return len(self.thinking_blocks) > 0

    @property
    def thinking_text(self) -> str:
        """Joined text of all thinking blocks (newline-separated)."""
        return "\n".join(b.thinking for b in self.thinking_blocks)

    @property
    def text(self) -> str:
        """Joined text of all text blocks (newline-separated)."""
        return "\n".join(b.text for b in self.text_blocks)

    @property
    def thinking_count(self) -> int:
        return len(self.thinking_blocks)

    @property
    def text_count(self) -> int:
        return len(self.text_blocks)

    @property
    def total_thinking_chars(self) -> int:
        return sum(len(b.thinking) for b in self.thinking_blocks)

    def thinking_blocks_texts(self) -> list[str]:
        """Return the thinking text of each thinking block, in order."""
        return [b.thinking for b in self.thinking_blocks]

    def thinking_dicts(self) -> list[dict[str, Any]]:
        """Return thinking blocks as dicts for round-tripping back to the API."""
        return [b.to_dict() for b in self.thinking_blocks]

    def text_dicts(self) -> list[dict[str, Any]]:
        """Return text blocks as dicts."""
        return [b.to_dict() for b in self.text_blocks]

    def all_dicts(self) -> list[dict[str, Any]]:
        """Return all original blocks (thinking + text + other) in original order."""
        # We need to reconstruct original order; store it during parsing
        return self._ordered_dicts

    # Set by from_content; not part of __init__
    _ordered_dicts: list[dict[str, Any]] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_content(cls, content: Any) -> "ThinkingResult":
        """Parse Anthropic response content into a ThinkingResult.

        Args:
            content: response.content — either a list of block dicts, a
                plain string, or an object with a .content attribute.
        """
        blocks = _to_block_list(content)

        thinking_blocks: list[ThinkingBlock] = []
        text_blocks: list[TextBlock] = []
        other_blocks: list[dict[str, Any]] = []
        ordered: list[dict[str, Any]] = []

        for block in blocks:
            raw = _block_as_dict(block)
            ordered.append(raw)
            btype = raw.get("type", "")

            if btype == "thinking":
                tb = ThinkingBlock(
                    thinking=raw.get("thinking", ""),
                    signature=raw.get("signature", ""),
                    raw=raw,
                )
                thinking_blocks.append(tb)

            elif btype == "text":
                text_blocks.append(TextBlock(text=raw.get("text", ""), raw=raw))

            else:
                other_blocks.append(raw)

        result = cls(
            thinking_blocks=thinking_blocks,
            text_blocks=text_blocks,
            other_blocks=other_blocks,
        )
        result._ordered_dicts = ordered
        return result


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def extract_thinking(content: Any) -> list[str]:
    """Extract all thinking texts from response content.

    Returns:
        List of thinking strings in order (may be empty).
    """
    return ThinkingResult.from_content(content).thinking_blocks_texts()


def extract_text(content: Any) -> str:
    """Extract and join all plain text blocks, excluding thinking blocks.

    Returns:
        Joined text string (newline-separated).
    """
    return ThinkingResult.from_content(content).text


def has_thinking(content: Any) -> bool:
    """Return True if the content contains any thinking blocks."""
    return ThinkingResult.from_content(content).has_thinking


def extract_thinking_dicts(content: Any) -> list[dict[str, Any]]:
    """Return thinking blocks as dicts ready to be passed back to the API."""
    return ThinkingResult.from_content(content).thinking_dicts()


def strip_thinking(content: Any) -> list[dict[str, Any]]:
    """Return content blocks with thinking blocks removed, preserving order.

    The relative order of the remaining (text and tool_use/other) blocks is
    kept identical to the original content. This matters when passing the
    stripped content back to the API as an assistant turn.

    Returns:
        List of block dicts with every ``type == "thinking"`` block removed.
    """
    result = ThinkingResult.from_content(content)
    return [b for b in result.all_dicts() if b.get("type") != "thinking"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_block_list(content: Any) -> list[Any]:
    """Normalize response content to a list of blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return content
    # Anthropic SDK response object: try .content
    if hasattr(content, "content"):
        return _to_block_list(content.content)
    return []


def _block_as_dict(block: Any) -> dict[str, Any]:
    """Convert a block (dict or SDK object) to a plain dict."""
    if isinstance(block, dict):
        return block
    # SDK objects (TextBlock, ThinkingBlock, ToolUseBlock) expose attributes
    result: dict[str, Any] = {}
    for attr in ("type", "text", "thinking", "signature", "id", "name", "input"):
        val = getattr(block, attr, None)
        if val is not None:
            result[attr] = val
    return result
