# llm-think-extract

Extract Claude extended-thinking blocks from Anthropic API responses. **Zero
dependencies** — standard library only.

When you call the Anthropic Messages API with [extended
thinking](https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking)
enabled, the response `content` is a list of typed blocks — `thinking`,
`text`, `tool_use`, and occasionally `redacted_thinking`. This library gives
you small, well-typed helpers to:

- pull out the model's **thinking** text separately from its **visible** answer,
- **strip** thinking blocks for display (while keeping order intact), and
- **round-trip** thinking blocks unchanged back into a follow-up turn, which
  Anthropic requires when continuing a tool-use conversation.

It works whether `content` is a list of plain dicts, a list of Anthropic SDK
block objects, a bare string, or a full response object.

## Install

```bash
pip install llm-think-extract
```

Requires Python 3.10+.

## Quick start

```python
from anthropic import Anthropic
from llm_think_extract import ThinkingResult

client = Anthropic()
response = client.messages.create(
    model="claude-opus-4-8",
    max_tokens=2048,
    thinking={"type": "adaptive"},
    messages=[{"role": "user", "content": "Is 1457 prime? Think it through."}],
)

result = ThinkingResult.from_content(response)

print(result.thinking_text)   # the model's reasoning
print(result.text)            # the visible answer, no reasoning
print(result.has_thinking)    # True
print(result.thinking_count)  # number of thinking blocks
```

No API key handy? `from_content` also accepts plain block dicts, so you can use
it without making a network call:

```python
from llm_think_extract import ThinkingResult, extract_thinking, extract_text

content = [
    {"type": "thinking", "thinking": "1457 = 31 * 47, so it is not prime.",
     "signature": "..."},
    {"type": "text", "text": "No, 1457 is not prime (1457 = 31 x 47)."},
]

result = ThinkingResult.from_content(content)
assert result.thinking_text == "1457 = 31 * 47, so it is not prime."
assert result.text == "No, 1457 is not prime (1457 = 31 x 47)."

# Module-level shortcuts when you only need one thing:
extract_thinking(content)  # ['1457 = 31 * 47, so it is not prime.']
extract_text(content)      # 'No, 1457 is not prime (1457 = 31 x 47).'
```

## Round-tripping for multi-turn tool use

When Claude uses a tool while thinking, you must send the original `thinking`
blocks (with their opaque `signature`) back unchanged in the next request, or
the API rejects the turn. `strip_thinking` and `thinking_dicts` make that easy
while preserving block order:

```python
from llm_think_extract import ThinkingResult

result = ThinkingResult.from_content(response)

# Pass the assistant turn back exactly as received (thinking + tool_use, in order):
assistant_turn = {"role": "assistant", "content": result.all_dicts()}

# Or drop the thinking blocks for a display-only transcript (order preserved):
display_blocks = result.thinking_dicts()  # just the thinking blocks
```

## API

### `ThinkingResult.from_content(content) -> ThinkingResult`

Parse Anthropic response content. `content` may be a list of block dicts, a
list of SDK block objects, a plain string (treated as a single text block),
`None`, or a response object exposing a `.content` attribute.

`ThinkingResult` exposes:

| Member | Type | Description |
| --- | --- | --- |
| `thinking_blocks` | `list[ThinkingBlock]` | thinking blocks, in order |
| `text_blocks` | `list[TextBlock]` | text blocks, in order |
| `other_blocks` | `list[dict]` | everything else (`tool_use`, `redacted_thinking`, …) |
| `has_thinking` | `bool` | whether any thinking block was found |
| `thinking_text` | `str` | all thinking text, newline-joined |
| `text` | `str` | all visible text, newline-joined |
| `thinking_count` | `int` | number of thinking blocks |
| `text_count` | `int` | number of text blocks |
| `total_thinking_chars` | `int` | combined length of all thinking text |
| `thinking_blocks_texts()` | `list[str]` | each thinking block's text |
| `thinking_dicts()` | `list[dict]` | thinking blocks as API-ready dicts |
| `text_dicts()` | `list[dict]` | text blocks as dicts |
| `all_dicts()` | `list[dict]` | every original block, original order |

### Module-level helpers

| Function | Returns | Description |
| --- | --- | --- |
| `extract_thinking(content)` | `list[str]` | all thinking texts, in order |
| `extract_text(content)` | `str` | visible text only, newline-joined |
| `has_thinking(content)` | `bool` | whether any thinking block exists |
| `extract_thinking_dicts(content)` | `list[dict]` | thinking blocks ready to send back |
| `strip_thinking(content)` | `list[dict]` | all blocks except thinking, **order preserved** |

### Data types

`ThinkingBlock(thinking, signature="", raw={})` and
`TextBlock(text, raw={})` are dataclasses; both expose `to_dict()` returning an
API-compatible block dict (the original `raw` dict is returned verbatim when
available).

## Zero dependencies

Standard library only (`dataclasses`, `typing`). Nothing to vendor, nothing to
audit. Ships with a `py.typed` marker so type checkers pick up the annotations.

## Development

Run the test suite with the standard library — no test runner to install:

```bash
python3 -m unittest discover -s tests
```

## License

MIT — see [LICENSE](LICENSE).
