from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class PlatformSpec:
    label: str
    query: str
    gpu_name_regex: str
    expected_sm: tuple[int, int] | None


@dataclasses.dataclass(frozen=True)
class SshInfo:
    user: str
    host: str
    port: int
