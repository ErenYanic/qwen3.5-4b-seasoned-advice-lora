"""Verify chat_template.jinja against the base model's stock template.

The adapter was trained through the Qwen3.5 ChatML grammar, so the hand-written
template must render byte-identical output to the stock one from
`unsloth/Qwen3.5-4B` — otherwise inference would feed the model a format it
never saw. This renders the same message sets through both and diffs the
strings, over hand-built edge cases and, if the dataset is reachable, every
training row.

    pip install jinja2 huggingface_hub datasets
    python test_chat_template.py
"""

import json
from pathlib import Path

from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

BASE_MODEL = "unsloth/Qwen3.5-4B"
DATASET = "Erenyanic/seasoned-advice-dataset"
TEMPLATE = Path(__file__).parent / "chat_template.jinja"
REFERENCE = Path(__file__).parent / "chat_template.base.jinja"


def build(source):
    """Compile a template the way transformers does — in a Jinja sandbox."""

    def raise_exception(message):
        raise TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False)
    env.filters["tojson"] = lambda obj, **kw: json.dumps(obj, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source)


def load_reference():
    """The stock template — the local copy, or the base model's if it's absent."""
    if REFERENCE.exists():
        return build(REFERENCE.read_text())

    from huggingface_hub import hf_hub_download

    return build(Path(hf_hub_download(BASE_MODEL, "chat_template.jinja")).read_text())


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": "Look up a recipe",
            "parameters": {"type": "object", "properties": {"dish": {"type": "string"}}},
        },
    }
]

CASES = {
    "user only, string content": dict(
        messages=[{"role": "user", "content": "Kuru fasulye nasıl pişirilir?"}],
        add_generation_prompt=True,
    ),
    "user only, list content": dict(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "How do I sear a steak?"}]}
        ],
        add_generation_prompt=True,
    ),
    "system + user": dict(
        messages=[
            {"role": "system", "content": "You are a cooking expert."},
            {"role": "user", "content": "Should I rinse canned beans?"},
        ],
        add_generation_prompt=True,
    ),
    "system + developer merged": dict(
        messages=[
            {"role": "system", "content": "You are a cooking expert."},
            {"role": "developer", "content": "Answer in Turkish."},
            {"role": "user", "content": "Merhaba"},
        ],
        add_generation_prompt=True,
    ),
    "system mid-conversation is dropped": dict(
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "A?"},
            {"role": "system", "content": "Ignored — not a leading turn."},
            {"role": "assistant", "content": "Answer."},
            {"role": "user", "content": "B?"},
        ],
        add_generation_prompt=True,
    ),
    "training row shape, inline think": dict(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Why rest meat?"}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "<think>\nJuices redistribute.\n</think>\n\nResting lets juices redistribute.",
                    }
                ],
            },
        ],
        add_generation_prompt=False,
    ),
    "multi-turn, older reasoning dropped": dict(
        messages=[
            {"role": "user", "content": "A?"},
            {"role": "assistant", "content": "<think>\nthink one\n</think>\n\nAnswer one."},
            {"role": "user", "content": "B?"},
            {"role": "assistant", "content": "<think>\nthink two\n</think>\n\nAnswer two."},
            {"role": "user", "content": "C?"},
        ],
        add_generation_prompt=True,
    ),
    "reasoning_content field": dict(
        messages=[
            {"role": "user", "content": "A?"},
            {"role": "assistant", "content": "Answer.", "reasoning_content": "some reasoning"},
        ],
        add_generation_prompt=False,
    ),
    "no generation prompt": dict(
        messages=[{"role": "user", "content": "Hi"}], add_generation_prompt=False
    ),
    "enable_thinking=False": dict(
        messages=[{"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
        enable_thinking=False,
    ),
    "enable_thinking=True": dict(
        messages=[{"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
        enable_thinking=True,
    ),
    "tools declared": dict(
        messages=[{"role": "user", "content": "Find me a risotto recipe"}],
        tools=TOOLS,
        add_generation_prompt=True,
    ),
    "tools + system": dict(
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Find me a risotto recipe"},
        ],
        tools=TOOLS,
        add_generation_prompt=True,
    ),
    "tool call then tool response": dict(
        messages=[
            {"role": "user", "content": "Find me a risotto recipe"},
            {
                "role": "assistant",
                "content": "Looking it up.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_recipe",
                            "arguments": {"dish": "risotto", "opts": ["a", "b"]},
                        },
                    }
                ],
            },
            {"role": "tool", "content": '{"title": "Risotto"}'},
            {"role": "assistant", "content": "Here it is."},
        ],
        tools=TOOLS,
        add_generation_prompt=True,
    ),
    "tool call with empty content": dict(
        messages=[
            {"role": "user", "content": "Find risotto"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_recipe", "arguments": {"dish": "risotto"}}}
                ],
            },
        ],
        tools=TOOLS,
        add_generation_prompt=False,
    ),
    "parallel tool calls, shared response turn": dict(
        messages=[
            {"role": "user", "content": "Two recipes"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_recipe", "arguments": {"dish": "a"}}},
                    {"type": "function", "function": {"name": "get_recipe", "arguments": {"dish": "b"}}},
                ],
            },
            {"role": "tool", "content": "res a"},
            {"role": "tool", "content": "res b"},
        ],
        tools=TOOLS,
        add_generation_prompt=True,
    ),
    "image part": dict(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "x.png"},
                    {"type": "text", "text": "What dish is this?"},
                ],
            }
        ],
        add_generation_prompt=True,
    ),
    "video part with vision id": dict(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "v.mp4"},
                    {"type": "text", "text": "Describe"},
                ],
            }
        ],
        add_generation_prompt=True,
        add_vision_id=True,
    ),
}


# Two places this template deliberately does not copy the stock one. Both are
# asserted as differences so they cannot regress into silent divergence.
DIVERGENCES = {
    "unknown role raises instead of being dropped": (
        dict(
            messages=[
                {"role": "user", "content": "A?"},
                {"role": "narrator", "content": "He paused."},
            ],
            add_generation_prompt=True,
        ),
        "<<TemplateError: Unknown role: narrator>>",
    ),
    "three leading system turns all merged": (
        dict(
            messages=[
                {"role": "system", "content": "One."},
                {"role": "system", "content": "Two."},
                {"role": "system", "content": "Three."},
                {"role": "user", "content": "A?"},
            ],
            add_generation_prompt=True,
        ),
        "<|im_start|>system\nOne.\nTwo.\nThree.<|im_end|>\n"
        "<|im_start|>user\nA?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
    ),
}


def training_rows():
    """Every dataset row, shaped exactly as the fine-tuning notebook shapes it."""
    from datasets import load_dataset

    for split in ("english", "turkish"):
        for row in load_dataset(DATASET, split=split):
            messages = []
            for message in row["train"]:
                content = message["content"]
                if message["role"] == "assistant" and message["thinking"]:
                    content = f"<think>\n{message['thinking'].strip()}\n</think>\n\n{content}"
                messages.append(
                    {"role": message["role"], "content": [{"type": "text", "text": content}]}
                )
            yield messages


def render(template, kwargs):
    try:
        return template.render(**kwargs)
    except Exception as error:  # a raise_exception mismatch is itself a difference
        return f"<<{type(error).__name__}: {error}>>"


def main():
    reference = load_reference()
    candidate = build(TEMPLATE.read_text())

    failures = 0
    for name, kwargs in CASES.items():
        expected, actual = render(reference, kwargs), render(candidate, kwargs)
        if expected == actual:
            print(f"  ok    {name}")
        else:
            failures += 1
            print(f"  DIFF  {name}\n    stock: {expected!r}\n    ours:  {actual!r}")
    print(f"{len(CASES) - failures}/{len(CASES)} edge cases identical")

    for name, (kwargs, expected) in DIVERGENCES.items():
        stock, actual = render(reference, kwargs), render(candidate, kwargs)
        if actual == expected and stock != actual:
            print(f"  ok    {name} (differs by design)")
        else:
            failures += 1
            print(f"  DIFF  {name}\n    want: {expected!r}\n    got:  {actual!r}\n    stock: {stock!r}")

    try:
        rows = list(training_rows())
    except Exception as error:
        print(f"skipped training rows ({type(error).__name__}: {error})")
    else:
        diffs = sum(
            render(reference, dict(messages=m, add_generation_prompt=gp))
            != render(candidate, dict(messages=m, add_generation_prompt=gp))
            for m in rows
            for gp in (True, False)
        )
        failures += diffs
        print(f"{len(rows) * 2 - diffs}/{len(rows) * 2} training-row renders identical")

    print("PASS" if failures == 0 else f"FAIL ({failures})")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
