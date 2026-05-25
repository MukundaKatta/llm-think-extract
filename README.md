# llm-think-extract

Extract Claude extended-thinking blocks from Anthropic responses. Zero dependencies.

## Install

```bash
pip install llm-think-extract
```

## Usage

```python
from llm_think_extract import ThinkingResult, extract_thinking, extract_text, has_thinking

result = ThinkingResult.from_content(response.content)
result.thinking_text     # joined thinking text
result.text              # joined visible text (no thinking)
result.has_thinking      # bool
result.thinking_count    # int

# Quick functions
thoughts = extract_thinking(response.content)  # list[str]
text = extract_text(response.content)          # str
if has_thinking(response.content): ...

# Round-trip thinking blocks for multi-turn
dicts = result.thinking_dicts()  # pass back to API unchanged
```

## Zero dependencies

Standard library only: `dataclasses`. Nothing else.
