from __future__ import annotations

import math
import re
import shlex
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .constants import BAD_VAST_STATES, REMOTE_ROOT
from .types import PlatformSpec, SshInfo
from .utils import eprint, now_stamp, parse_json_loose


def redact_command(cmd: list[str], secret: str | None) -> str:
    redacted = ["***" if secret and part == secret else part for part in cmd]
    return " ".join(shlex.quote(part) for part in redacted)


class VastCli:
    def __init__(self, api_key: str | None, dry_run: bool = False) -> None:
        self.api_key = api_key
        self.dry_run = dry_run
        if shutil.which("vastai") is None and not dry_run:
            raise SystemExit(
                "The Vast.ai CLI was not found. Install it with: python -m pip install vastai"
            )

    def run(
        self,
        args: list[str],
        *,
        raw: bool = True,
        check: bool = True,
        capture: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["vastai", *args]
        if raw and "--raw" not in cmd:
            cmd.append("--raw")
        if self.api_key:
            cmd.extend(["--api-key", self.api_key])
        eprint(f"$ {redact_command(cmd, self.api_key)}")
        if self.dry_run:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        input_text = "y\n" if args[:2] == ["destroy", "instance"] else None
        return subprocess.run(
            cmd,
            check=check,
            capture_output=capture,
            input=input_text,
            text=True,
        )

    def json(self, args: list[str]) -> Any:
        completed = self.run(args, raw=True, capture=True)
        return parse_json_loose(completed.stdout)


def normalize_offers(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [offer for offer in data if isinstance(offer, dict)]
    if isinstance(data, dict):
        for key in ("offers", "results", "instances"):
            value = data.get(key)
            if isinstance(value, list):
                return [offer for offer in value if isinstance(offer, dict)]
    raise ValueError(f"Could not find offer list in Vast output: {type(data).__name__}")


def offer_id(offer: dict[str, Any]) -> int:
    for key in ("id", "ask_contract_id", "bundle_id"):
        if key in offer and offer[key] is not None:
            return int(offer[key])
    raise ValueError(f"Offer has no id-like field: {offer}")


def offer_price(offer: dict[str, Any]) -> float:
    for key in (
        "dph_total",
        "discounted_dph_total",
        "rented_dph_total",
        "dph_total_adj",
        "dph",
        "min_bid",
    ):
        value = offer.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return math.inf


def offer_host_id(offer: dict[str, Any]) -> int | None:
    value = offer.get("host_id")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def offer_gpu_name(offer: dict[str, Any]) -> str:
    for key in ("gpu_name", "gpu_name_str", "gpu_display_name"):
        value = offer.get(key)
        if value:
            return str(value)
    return ""


def read_ssh_public_key_arg(ssh_key: str) -> str:
    key_path = Path(ssh_key).expanduser()
    if key_path.exists():
        return key_path.read_text(encoding="utf-8").strip()
    return ssh_key.strip()


def select_offer(
    vast: VastCli,
    spec: PlatformSpec,
    *,
    max_dph: float | None,
    exclude_host_ids: set[int],
) -> dict[str, Any]:
    data = vast.json(["search", "offers", spec.query, "-o", "dph"])
    offers = normalize_offers(data)
    pattern = re.compile(spec.gpu_name_regex, flags=re.IGNORECASE)
    matching = [offer for offer in offers if pattern.search(offer_gpu_name(offer))]
    matching.sort(key=offer_price)
    if max_dph is not None:
        matching = [offer for offer in matching if offer_price(offer) <= max_dph]
    if exclude_host_ids:
        matching = [
            offer for offer in matching if offer_host_id(offer) not in exclude_host_ids
        ]
    if not matching:
        seen = ", ".join(
            sorted({offer_gpu_name(offer) or "<unknown>" for offer in offers})[:10]
        )
        raise RuntimeError(
            f"No {spec.label} offers matched the query and price cap. "
            f"First GPU names returned by the broad query: {seen or 'none'}"
        )
    selected = matching[0]
    eprint(
        f"Selected {spec.label} offer {offer_id(selected)} "
        f"({offer_gpu_name(selected)}, host {offer_host_id(selected)}, "
        f"${offer_price(selected):.4g}/hr)."
    )
    return selected


def create_instance(
    vast: VastCli,
    offer: dict[str, Any],
    *,
    image: str,
    disk_gb: int,
    label: str,
    ssh_public_key: str | None = None,
) -> int:
    onstart_parts = [
        f"mkdir -p {REMOTE_ROOT}",
    ]
    if ssh_public_key:
        onstart_parts.extend(
            [
                "mkdir -p /root/.ssh",
                "chmod 700 /root/.ssh",
                (
                    "grep -qxF "
                    f"{shlex.quote(ssh_public_key)} /root/.ssh/authorized_keys "
                    f"2>/dev/null || printf '%s\\n' {shlex.quote(ssh_public_key)} "
                    ">> /root/.ssh/authorized_keys"
                ),
                "chmod 600 /root/.ssh/authorized_keys",
            ]
        )
    onstart_parts.append("nvidia-smi")
    onstart = " && ".join(onstart_parts)
    data = vast.json(
        [
            "create",
            "instance",
            str(offer_id(offer)),
            "--image",
            image,
            "--disk",
            str(disk_gb),
            "--label",
            f"precision-matrix-{label.lower()}-{now_stamp()}",
            "--ssh",
            "--direct",
            "--onstart-cmd",
            onstart,
        ]
    )
    if isinstance(data, dict):
        for key in ("new_contract", "id", "instance_id"):
            if key in data:
                instance_id = int(data[key])
                eprint(f"Created {label} instance {instance_id}.")
                return instance_id
    raise RuntimeError(f"Could not parse instance id from create output: {data}")


def attach_ssh_key(vast: VastCli, instance_id: int, ssh_key: str) -> None:
    ssh_key = read_ssh_public_key_arg(ssh_key)
    vast.run(["attach", "ssh", str(instance_id), ssh_key], raw=True)


def show_instance(vast: VastCli, instance_id: int) -> dict[str, Any]:
    data = vast.json(["show", "instance", str(instance_id)])
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected show instance output: {data}")
    return data


def instance_status(data: dict[str, Any]) -> str | None:
    if "actual_status" in data:
        actual_status = data.get("actual_status")
        return str(actual_status) if actual_status else "provisioning"
    for key in ("status", "cur_state"):
        value = data.get(key)
        if value:
            return str(value)
    return None


def wait_for_instance(
    vast: VastCli,
    instance_id: int,
    *,
    timeout_s: int,
    poll_s: int,
) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_status = None
    while time.time() < deadline:
        data = show_instance(vast, instance_id)
        status = instance_status(data)
        if status != last_status:
            eprint(f"Instance {instance_id} status: {status}")
            last_status = status
        if status == "running":
            return data
        if status in BAD_VAST_STATES:
            raise RuntimeError(f"Instance {instance_id} entered bad state {status!r}.")
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for Vast instance {instance_id}.")


def parse_ssh_info(text: str) -> SshInfo:
    text = text.strip()
    try:
        data = parse_json_loose(text)
    except Exception:
        data = None
    if isinstance(data, dict):
        for key in ("ssh_url", "url", "ssh"):
            if data.get(key):
                text = str(data[key]).strip()
                break
    if text.startswith("ssh://"):
        parsed = urllib.parse.urlparse(text)
        if parsed.hostname and parsed.port:
            return SshInfo(parsed.username or "root", parsed.hostname, parsed.port)
    match = re.search(r"ssh\s+(\S+@[\w.-]+)\s+-p\s+(\d+)", text)
    if match:
        user, host = match.group(1).split("@", 1)
        return SshInfo(user, host, int(match.group(2)))
    match = re.search(r"ssh\s+-p\s+(\d+)\s+(\S+@[\w.-]+)", text)
    if match:
        user, host = match.group(2).split("@", 1)
        return SshInfo(user, host, int(match.group(1)))
    match = re.search(r"(\w+)@([\w.-]+):(\d+)", text)
    if match:
        return SshInfo(match.group(1), match.group(2), int(match.group(3)))
    raise ValueError(f"Could not parse Vast ssh-url output: {text!r}")


def get_ssh_info(vast: VastCli, instance_id: int) -> SshInfo:
    data = show_instance(vast, instance_id)
    proxy_host = data.get("ssh_host")
    proxy_port = data.get("ssh_port")
    if proxy_host and proxy_port:
        info = SshInfo("root", str(proxy_host), int(proxy_port))
        eprint(
            f"SSH proxy endpoint for {instance_id}: "
            f"{info.user}@{info.host}:{info.port}"
        )
        return info
    completed = vast.run(["ssh-url", str(instance_id)], raw=False, capture=True)
    info = parse_ssh_info(completed.stdout)
    eprint(f"SSH endpoint for {instance_id}: {info.user}@{info.host}:{info.port}")
    return info


def ssh_command(
    info: SshInfo,
    command: str,
    *,
    identity: str | None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        "ssh",
        "-p",
        str(info.port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=20",
    ]
    if identity:
        cmd.extend(["-i", identity])
    cmd.append(f"{info.user}@{info.host}")
    cmd.append("bash -lc " + shlex.quote(command))
    eprint(f"$ {redact_command(cmd, None)}")
    return subprocess.run(cmd, check=check, text=True)


def wait_for_ssh(
    info: SshInfo,
    *,
    identity: str | None,
    timeout_s: int,
    poll_s: int,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        completed = ssh_command(
            info,
            "true",
            identity=identity,
            check=False,
        )
        if completed.returncode == 0:
            return
        time.sleep(poll_s)
    raise TimeoutError(
        f"Timed out waiting for SSH on {info.user}@{info.host}:{info.port}."
    )


def scp_base_command(info: SshInfo, *, identity: str | None) -> list[str]:
    cmd = [
        "scp",
        "-P",
        str(info.port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=20",
    ]
    if identity:
        cmd.extend(["-i", identity])
    return cmd


def scp_to_remote(
    info: SshInfo,
    local: Path,
    remote: str,
    *,
    identity: str | None,
) -> None:
    cmd = scp_base_command(info, identity=identity)
    cmd.extend([str(local), f"{info.user}@{info.host}:{remote}"])
    eprint(f"$ {redact_command(cmd, None)}")
    subprocess.run(cmd, check=True, text=True)


def scp_from_remote(
    info: SshInfo,
    remote: str,
    local_dir: Path,
    *,
    identity: str | None,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = scp_base_command(info, identity=identity)
    cmd.extend(["-r", f"{info.user}@{info.host}:{remote}", str(local_dir)])
    eprint(f"$ {redact_command(cmd, None)}")
    subprocess.run(cmd, check=True, text=True)


def tar_from_remote(
    info: SshInfo,
    remote: str,
    local_dir: Path,
    *,
    identity: str | None,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_path = Path(remote)
    parent = str(remote_path.parent)
    name = remote_path.name
    ssh_cmd = [
        "ssh",
        "-p",
        str(info.port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=20",
    ]
    if identity:
        ssh_cmd.extend(["-i", identity])
    ssh_cmd.append(f"{info.user}@{info.host}")
    ssh_cmd.append("bash -lc " + shlex.quote(f"tar -C {shlex.quote(parent)} -cf - {shlex.quote(name)}"))
    tar_cmd = ["tar", "-C", str(local_dir), "-xf", "-"]
    eprint(f"$ {redact_command(ssh_cmd, None)} | {redact_command(tar_cmd, None)}")
    ssh_proc = subprocess.Popen(ssh_cmd, stdout=subprocess.PIPE, text=False)
    assert ssh_proc.stdout is not None
    tar_proc = subprocess.Popen(tar_cmd, stdin=ssh_proc.stdout, text=False)
    ssh_proc.stdout.close()
    tar_return = tar_proc.wait()
    ssh_return = ssh_proc.wait()
    if ssh_return != 0:
        raise subprocess.CalledProcessError(ssh_return, ssh_cmd)
    if tar_return != 0:
        raise subprocess.CalledProcessError(tar_return, tar_cmd)


def scp_dir_to_remote(
    info: SshInfo,
    local: Path,
    remote_parent: str,
    *,
    identity: str | None,
) -> None:
    cmd = scp_base_command(info, identity=identity)
    cmd.extend(["-r", str(local), f"{info.user}@{info.host}:{remote_parent}"])
    eprint(f"$ {redact_command(cmd, None)}")
    subprocess.run(cmd, check=True, text=True)


def copy_to_instance(
    vast: VastCli,
    local: Path,
    instance_id: int,
    remote: str,
    *,
    identity: str | None,
) -> None:
    cmd = ["copy", f"local:{local}", f"C.{instance_id}:{remote}"]
    if identity:
        cmd.extend(["-i", identity])
    vast.run(cmd, raw=False)


def copy_from_instance(
    vast: VastCli,
    instance_id: int,
    remote: str,
    local: Path,
    *,
    identity: str | None,
) -> None:
    local.mkdir(parents=True, exist_ok=True)
    cmd = ["copy", f"C.{instance_id}:{remote}", f"local:{local}"]
    if identity:
        cmd.extend(["-i", identity])
    vast.run(cmd, raw=False)
