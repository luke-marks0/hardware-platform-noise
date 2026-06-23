from __future__ import annotations

from typing import Any

from .constants import BASE_PROMPTS


def wildchat_text_from_conversation(
    conversation: Any,
    *,
    mode: str = "first-user",
) -> str:
    if not isinstance(conversation, list):
        return ""
    messages = [message for message in conversation if isinstance(message, dict)]
    if mode == "first-user":
        for message in messages:
            if str(message.get("role", "")).lower() == "user":
                return str(message.get("content") or "").strip()
        return ""
    if mode == "conversation":
        parts: list[str] = []
        for message in messages:
            role = str(message.get("role") or "message").strip().title()
            content = str(message.get("content") or "").strip()
            if content:
                parts.append(f"{role}: {content}")
        return "\n".join(parts).strip()
    raise RuntimeError(f"Unsupported WildChat prompt mode: {mode}")


def builtin_prompt_records() -> list[dict[str, Any]]:
    return [
        {
            "source": "builtin",
            "id": f"builtin-{index}",
            "text": text,
        }
        for index, text in enumerate(BASE_PROMPTS)
    ]


def load_wildchat_prompt_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "WildChat prompts require the datasets package. Install it with: "
            "python -m pip install datasets"
        ) from exc

    dataset_name = str(config.get("prompt_dataset") or "allenai/WildChat")
    split = str(config.get("prompt_split") or "train")
    language = config.get("prompt_language")
    mode = str(config.get("prompt_mode") or "first-user")
    prompt_count = int(config.get("prompt_count") or 512)
    min_chars = int(config.get("prompt_min_chars") or 24)
    shuffle_buffer = int(config.get("prompt_shuffle_buffer") or 10_000)
    seed = int(config.get("seed") or 0)

    dataset = load_dataset(dataset_name, split=split, streaming=True)
    if shuffle_buffer > 0:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)

    records: list[dict[str, Any]] = []
    for row in dataset:
        if language and row.get("language") != language:
            continue
        if bool(row.get("toxic")) or bool(row.get("redacted")):
            continue
        text = wildchat_text_from_conversation(row.get("conversation"), mode=mode)
        if len(text) < min_chars:
            continue
        records.append(
            {
                "source": dataset_name,
                "split": split,
                "id": row.get("conversation_id"),
                "language": row.get("language"),
                "model": row.get("model"),
                "turn": row.get("turn"),
                "mode": mode,
                "text": text,
            }
        )
        if len(records) >= prompt_count:
            break

    if len(records) < prompt_count:
        raise RuntimeError(
            f"Only found {len(records)} usable WildChat prompts; requested {prompt_count}."
        )
    return records


def load_prompt_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    source = str(config.get("prompt_source") or "builtin").lower()
    if source == "builtin":
        return builtin_prompt_records()
    if source == "wildchat":
        return load_wildchat_prompt_records(config)
    raise RuntimeError(f"Unsupported prompt source: {source}")


def prompt_corpus_text(records: list[dict[str, Any]]) -> str:
    return "\n\n".join(str(record.get("text") or "").strip() for record in records)
