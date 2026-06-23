from __future__ import annotations

from gpu_noise.prompts import prompt_corpus_text, wildchat_text_from_conversation


def test_wildchat_first_user_prompt() -> None:
    conversation = [
        {"role": "system", "content": "ignore"},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
    ]

    assert (
        wildchat_text_from_conversation(conversation, mode="first-user")
        == "What is the capital of France?"
    )


def test_wildchat_conversation_text_labels_roles() -> None:
    conversation = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]

    assert wildchat_text_from_conversation(conversation, mode="conversation") == (
        "User: Hello\nAssistant: Hi"
    )


def test_prompt_corpus_text_joins_records() -> None:
    records = [{"text": "first"}, {"text": "second"}]

    assert prompt_corpus_text(records) == "first\n\nsecond"
