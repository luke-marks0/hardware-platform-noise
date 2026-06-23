from __future__ import annotations

import math

import torch

from gpu_noise.metrics import added_surprisal_bits, nats_to_bits, token_surprisal_nats


def test_token_surprisal_is_negative_log_probability() -> None:
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.5, 3.0]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)

    surprisals = token_surprisal_nats(logits, targets)
    expected = -torch.log_softmax(logits, dim=-1)[torch.arange(2), targets]

    torch.testing.assert_close(surprisals, expected)


def test_identical_cross_surprisal_has_zero_added_bits_over_self() -> None:
    logits = torch.tensor([[3.0, 1.0, 0.0], [0.5, 2.0, -0.5]], dtype=torch.float32)
    targets = torch.argmax(logits, dim=-1)

    self_bits = token_surprisal_nats(logits, targets).mean().item() / math.log(2.0)
    cross_bits = token_surprisal_nats(logits, targets).mean().item() / math.log(2.0)

    assert added_surprisal_bits(cross_bits, self_bits) == 0.0


def test_raw_surprisal_is_not_added_entropy() -> None:
    raw_bits = nats_to_bits(math.log(4.0))
    self_bits = nats_to_bits(math.log(3.0))

    assert raw_bits == 2.0
    assert math.isclose(added_surprisal_bits(raw_bits, self_bits), 2.0 - math.log2(3.0))
