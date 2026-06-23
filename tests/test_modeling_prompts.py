from __future__ import annotations

from gpu_noise.modeling import build_prompt_record_contexts


class WhitespaceTokenizer:
    model_max_length = 6

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def test_prompt_contexts_filter_short_and_too_long_records() -> None:
    records = [
        {"id": "short", "text": "one two"},
        {"id": "usable", "text": "one two three four five"},
        {"id": "too-long", "text": "one two three four five six seven"},
        {"id": "usable-2", "text": "one two three four"},
    ]

    contexts, sources = build_prompt_record_contexts(
        WhitespaceTokenizer(),
        prompt_records=records,
        num_samples=2,
        context_length=4,
        seed=123,
    )

    assert [source["id"] for source in sources] == ["usable", "usable-2"]
    assert [len(context) for context in contexts] == [4, 4]
