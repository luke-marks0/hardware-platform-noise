from __future__ import annotations

import re

from .types import PlatformSpec


def default_platform_specs(disk_gb: int) -> dict[str, PlatformSpec]:
    common = (
        "num_gpus=1 rentable=true verified=true direct_port_count>=1 "
        f"disk_space>={disk_gb} inet_down>=100 cuda_vers>=12.4"
    )
    return {
        "H100": PlatformSpec(
            label="H100",
            query=f"compute_cap>=900 gpu_ram>=70 {common}",
            gpu_name_regex=r"\bH100\b",
            expected_sm=(9, 0),
        ),
        "H200": PlatformSpec(
            label="H200",
            query=f"compute_cap>=900 gpu_ram>=100 {common}",
            gpu_name_regex=r"\bH200\b",
            expected_sm=(9, 0),
        ),
        "L40S": PlatformSpec(
            label="L40S",
            query=f"compute_cap>=890 compute_cap<900 gpu_ram>=40 gpu_ram<=64 {common}",
            gpu_name_regex=r"\bL40S\b",
            expected_sm=(8, 9),
        ),
        "A100": PlatformSpec(
            label="A100",
            query=f"compute_cap>=800 compute_cap<900 gpu_ram>=40 {common}",
            gpu_name_regex=r"\bA100\b",
            expected_sm=(8, 0),
        ),
        "RTX4090": PlatformSpec(
            label="RTX4090",
            query=f"compute_cap>=890 compute_cap<900 gpu_ram>=20 gpu_ram<=32 {common}",
            gpu_name_regex=r"\bRTX\s*4090\b|\b4090\b",
            expected_sm=(8, 9),
        ),
        "RTX6000Ada": PlatformSpec(
            label="RTX6000Ada",
            query=f"compute_cap>=890 compute_cap<900 gpu_ram>=40 {common}",
            gpu_name_regex=r"\bRTX\s*6000\s*Ada\b|\bRTX\s*6000Ada\b|\b6000Ada\b",
            expected_sm=(8, 9),
        ),
        "BLACKWELL": PlatformSpec(
            label="BLACKWELL",
            query=f"compute_cap>=1200 gpu_ram>=24 {common}",
            gpu_name_regex=r"\bRTX\b|\bGB\b|\bB[0-9]{3}\b|\bBlackwell\b",
            expected_sm=(12, 0),
        ),
    }


def parse_platform_query_overrides(items: list[str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(
                f"Invalid --platform-query {item!r}; expected LABEL=query text"
            )
        label, query = item.split("=", 1)
        label = label.strip()
        query = query.strip()
        if not label or not query:
            raise SystemExit(
                f"Invalid --platform-query {item!r}; expected LABEL=query text"
            )
        overrides[label] = query
    return overrides


def parse_platform_regex_overrides(items: list[str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(
                f"Invalid --platform-regex {item!r}; expected LABEL=regex"
            )
        label, pattern = item.split("=", 1)
        label = label.strip()
        pattern = pattern.strip()
        if not label or not pattern:
            raise SystemExit(
                f"Invalid --platform-regex {item!r}; expected LABEL=regex"
            )
        overrides[label] = pattern
    return overrides


def parse_platform_sm_overrides(items: list[str] | None) -> dict[str, tuple[int, int] | None]:
    overrides: dict[str, tuple[int, int] | None] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(
                f"Invalid --platform-sm {item!r}; expected LABEL=MAJOR.MINOR or LABEL=none"
            )
        label, value = item.split("=", 1)
        label = label.strip()
        value = value.strip().lower()
        if not label or not value:
            raise SystemExit(
                f"Invalid --platform-sm {item!r}; expected LABEL=MAJOR.MINOR or LABEL=none"
            )
        if value in {"none", "skip", "any"}:
            overrides[label] = None
            continue
        match = re.fullmatch(r"(\d+)(?:[.](\d+))?", value)
        if not match:
            raise SystemExit(
                f"Invalid --platform-sm {item!r}; expected LABEL=MAJOR.MINOR or LABEL=none"
            )
        major = int(match.group(1))
        minor = int(match.group(2) or 0)
        overrides[label] = (major, minor)
    return overrides


def build_platform_specs(
    *,
    disk_gb: int,
    platform_query: list[str] | None,
    platform_regex: list[str] | None = None,
    platform_sm: list[str] | None = None,
) -> dict[str, PlatformSpec]:
    specs = default_platform_specs(disk_gb)
    query_overrides = parse_platform_query_overrides(platform_query)
    regex_overrides = parse_platform_regex_overrides(platform_regex)
    sm_overrides = parse_platform_sm_overrides(platform_sm)
    for label in sorted(set(query_overrides) | set(regex_overrides) | set(sm_overrides)):
        old = specs.get(
            label,
            PlatformSpec(
                label=label,
                query=query_overrides.get(label, ""),
                gpu_name_regex=regex_overrides.get(label, re.escape(label)),
                expected_sm=sm_overrides.get(label),
            ),
        )
        specs[label] = PlatformSpec(
            label=label,
            query=query_overrides.get(label, old.query),
            gpu_name_regex=regex_overrides.get(label, old.gpu_name_regex),
            expected_sm=sm_overrides.get(label, old.expected_sm),
        )
    return specs
