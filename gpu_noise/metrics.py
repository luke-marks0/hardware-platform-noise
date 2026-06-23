from __future__ import annotations

import math
from typing import Any


def token_surprisal_nats(logits: Any, target_token_ids: Any) -> Any:
    """Return -log p(target_token_id) for each row of logits."""
    logits_f32 = logits.float()
    token_logits = logits_f32.gather(1, target_token_ids.reshape(-1, 1)).squeeze(1)
    return logits_f32.logsumexp(dim=-1) - token_logits


def nats_to_bits(value: float) -> float:
    return value / math.log(2.0)


def added_surprisal_bits(cross_surprisal_bits: float, self_surprisal_bits: float) -> float:
    return cross_surprisal_bits - self_surprisal_bits
