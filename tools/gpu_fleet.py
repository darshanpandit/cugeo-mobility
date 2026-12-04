#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dispatch CUDA builds, sanitizers, and oracle checks across SSH GPU hosts (ai-beast, erebus).

Reads host targets from CUGEO_FLEET_HOSTS (JSON or comma-separated host specs) or
the JSON file named by CUGEO_FLEET_CONFIG, stages CUGEO_SSH_PRIVATE_KEY into a 0600
ephemeral keyfile when set, syncs the requested worktree to an isolated remote
directory, acquires a per-host flock GPU slot, and prints structured JSON results.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOSTS = ["ai-beast", "erebus"]


def load_hosts() -> list[dict]:
    env_spec = os.environ.get("CUGEO_FLEET_HOSTS", "").strip()
    if env_spec:
        if env_spec.startswith("["):
            return json.loads(env_spec)
        return [{"name": h.strip(), "target": h.strip(), "port": 22} for h in env_spec.split(",") if h.strip()]
    config_env = os.environ.get("CUGEO_FLEET_CONFIG", "").strip()
    if config_env:
        config_path = Path(config_env)
        if not config_path.exists():
            raise FileNotFoundError(f"CUGEO_FLEET_CONFIG path does not exist: {config_path}")
        return json.loads(config_path.read_text(encoding="utf-8"))
    return [{"name": name, "target": name, "port": 22} for name in DEFAULT_HOSTS]


@contextmanager
def ephemeral_ssh_key():
    raw_key = os.environ.get("CUGEO_SSH_PRIVATE_KEY", "").strip()
    if not raw_key:
        yield None
        return
    fd, path = tempfile.mkstemp(prefix="cugeo_ssh_", suffix=".key")
    try:
        os.fchmod(fd, 0o600)
        payload = raw_key + ("\n" if not raw_key.endswith("\n") else "")
        os.write(fd, payload.encode("utf-8"))
        os.close(fd)
        yield path
    finally:
        if os.path.exists(path):
            os.unlink(path)


def ssh_base_args(host: dict, key_path: str | None, connect_timeout: int = 10) -> list[str]:
    args = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={connect_timeout}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-p", str(host.get("port", 22)),
    ]
    if key_path:
        args.extend(["-i", key_path])
    if host.get("jump_host"):
        args.extend(["-J", host["jump_host"]])
    args.append(host["target"])
    return args


PROBE_SCRIPT = r"""
set -u
echo "KERNEL=$(uname -srm)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits
else
  echo "NO_NVIDIA_SMI"
fi
echo "---TOOLS---"
for tool in nvcc compute-sanitizer rustc cargo uv python3 cmake ninja; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "$tool=$("$tool" --version 2>&1 | head -n 1)"
  else
    echo "$tool=MISSING"
  fi
done
"""


def probe_host(host: dict, key_path: str | None) -> dict:
    t0 = time.monotonic()
    proc = subprocess.run(
        [*ssh_base_args(host, key_path), "bash", "-s"],
        input=PROBE_SCRIPT,
        text=True,
        capture_output=True,
    )
    elapsed = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        return {
            "name": host["name"],
            "target": host["target"],
            "reachable": False,
            "exit_code": proc.returncode,
            "duration_s": elapsed,
            "error": proc.stderr.strip() or proc.stdout.strip(),
        }
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    gpus = []
    tools = {}
    kernel = ""
    in_tools = False
    for line in lines:
        if line == "---TOOLS---":
            in_tools = True
            continue
        if line.startswith("KERNEL="):
            kernel = line.removeprefix("KERNEL=")
        elif in_tools and "=" in line:
            k, v = line.split("=", 1)
            tools[k] = v
        elif not in_tools and line != "NO_NVIDIA_SMI":
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 7:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "compute_cap": parts[2],
                    "driver_version": parts[3],
                    "memory_total_mib": int(parts[4]),
                    "memory_free_mib": int(parts[5]),
                    "utilization_pct": int(parts[6]),
                })
    return {
        "name": host["name"],
        "target": host["target"],
        "reachable": True,
        "duration_s": elapsed,
        "kernel": kernel,
        "gpus": gpus,
        "tools": tools,
    }


def select_host(hosts: list[dict], requested: str, key_path: str | None) -> tuple[dict, dict]:
    candidates = hosts if requested == "auto" else [h for h in hosts if h["name"] == requested or h["target"] == requested]
    if not candidates:
        raise ValueError(f"unknown host {requested!r}; configured: {[h['name'] for h in hosts]}")
    probes = [probe_host(h, key_path) for h in candidates]
    reachable = [(h, p) for h, p in zip(candidates, probes) if p["reachable"] and p.get("gpus")]
    if not reachable:
        raise RuntimeError(json.dumps({"refusal_class": "resource_limit", "reason": "no reachable GPU host", "probes": probes}))
    best_host, best_probe = max(
        reachable,
        key=lambda item: max((g["memory_free_mib"] - g["utilization_pct"] * 128) for g in item[1]["gpus"]),
    )
    return best_host, best_probe


def sync_and_exec(host: dict, worktree: Path, subdir: str, command: list[str], timeout: int, key_path: str | None) -> dict:
    head = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        text=True, capture_output=True, check=False,
    ).stdout.strip() or "uncommitted"
    remote_root = f"/tmp/cugeo-fleet/{os.environ.get('USER', 'agent')}/{head[:12]}"
    tar_cmd = [
        "tar", "-C", str(worktree),
        "--exclude=.git", "--exclude=target", "--exclude=__pycache__", "--exclude=.venv",
        "-czf", "-", subdir,
    ]
    unpack_cmd = f"mkdir -p {shlex.quote(remote_root)} && tar -xzf - -C {shlex.quote(remote_root)}"
    t_sync = time.monotonic()
    p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    p_ssh = subprocess.run([*ssh_base_args(host, key_path), unpack_cmd], stdin=p_tar.stdout, capture_output=True, text=True)
    p_tar.wait()
    if p_tar.returncode != 0 or p_ssh.returncode != 0:
        return {
            "status": "sync_failed",
            "host": host["name"],
            "exit_code": p_ssh.returncode or p_tar.returncode,
            "stderr": p_ssh.stderr.strip(),
        }
    sync_s = round(time.monotonic() - t_sync, 3)

    quoted_cmd = " ".join(shlex.quote(part) for part in command)
    remote_env_cmd = f'export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"; {quoted_cmd}'
    remote_run = (
        f"mkdir -p /tmp/cugeo-fleet-locks && "
        f"cd {shlex.quote(remote_root)}/{shlex.quote(subdir)} && "
        f"flock --timeout {int(timeout)} /tmp/cugeo-fleet-locks/gpu0.lock bash -c {shlex.quote(remote_env_cmd)}"
    )
    t_exec = time.monotonic()
    proc = subprocess.run(
        [*ssh_base_args(host, key_path), remote_run],
        text=True, capture_output=True, timeout=timeout + 30,
    )
    exec_s = round(time.monotonic() - t_exec, 3)
    return {
        "status": "ok" if proc.returncode == 0 else "failed",
        "host": host["name"],
        "commit": head,
        "sync_duration_s": sync_s,
        "exec_duration_s": exec_s,
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


QUALIFY_SCRIPT = (
    "set -euo pipefail && "
    "RUSTFLAGS='-D warnings' cargo test --release && "
    "RUSTFLAGS='-D warnings' cargo build --release -p cugeo-mobility-cuda --bin gpu_oracle_gate && "
    "./target/release/gpu_oracle_gate && "
    "if command -v compute-sanitizer >/dev/null 2>&1; then "
    "compute-sanitizer --tool memcheck --error-exitcode=1 ./target/release/gpu_oracle_gate; "
    "fi"
)


def resolve_host_filter(hosts: list[dict], spec: str) -> list[dict]:
    if spec == "all":
        return hosts
    wanted = {part.strip() for part in spec.split(",") if part.strip()}
    matched = [h for h in hosts if h["name"] in wanted or h["target"] in wanted]
    if not matched:
        raise ValueError(f"unknown host(s) {spec!r}; configured: {[h['name'] for h in hosts]}")
    return matched


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_probe = sub.add_parser("probe", help="Probe GPU capabilities and toolchains on ai-beast and erebus")
    p_probe.add_argument("--host", "--hosts", dest="hosts_spec", default="all")

    p_exec = sub.add_parser("exec", help="Sync a directory and run a GPU-locked command on ai-beast or erebus")
    p_exec.add_argument("--host", default="auto", help="Host name (ai-beast, erebus, or auto)")
    p_exec.add_argument("--worktree", type=Path, default=ROOT)
    p_exec.add_argument("--subdir", default=".", help="Subdirectory relative to worktree to sync and enter")
    p_exec.add_argument("--timeout", type=int, default=600)
    p_exec.add_argument("command", nargs=argparse.REMAINDER)

    p_run = sub.add_parser(
        "run",
        help="Run full GPU qualification (cargo test, gpu_oracle_gate, and compute-sanitizer) across fleet hosts",
    )
    p_run.add_argument("--host", "--hosts", dest="hosts_spec", default="all")
    p_run.add_argument("--worktree", type=Path, default=ROOT)
    p_run.add_argument("--subdir", default=".")
    p_run.add_argument("--timeout", type=int, default=900)

    args = parser.parse_args(argv)
    hosts = load_hosts()
    with ephemeral_ssh_key() as key_path:
        if args.cmd == "probe":
            targets = resolve_host_filter(hosts, args.hosts_spec)
            results = [probe_host(h, key_path) for h in targets]
            print(json.dumps(results, indent=2))
            return 0 if results and all(r["reachable"] for r in results) else 77
        if args.cmd == "exec":
            cmd = args.command[1:] if args.command and args.command[0] == "--" else args.command
            if not cmd:
                parser.error("supply a command after --")
            try:
                chosen_host, probe = select_host(hosts, args.host, key_path)
            except Exception as exc:
                print(str(exc), file=sys.stderr)
                return 77
            res = sync_and_exec(chosen_host, args.worktree.resolve(), args.subdir, cmd, args.timeout, key_path)
            res["gpu_probe"] = probe["gpus"]
            print(json.dumps(res, indent=2))
            return res["exit_code"]
        if args.cmd == "run":
            targets = resolve_host_filter(hosts, args.hosts_spec)
            probes = [probe_host(h, key_path) for h in targets]
            reachable = [(h, p) for h, p in zip(targets, probes) if p["reachable"] and p.get("gpus")]
            if not reachable:
                print(
                    json.dumps(
                        {"refusal_class": "resource_limit", "reason": "no reachable GPU host", "probes": probes},
                        indent=2,
                    ),
                    file=sys.stderr,
                )
                return 77
            suite_results = []
            overall_rc = 0
            for host_cfg, probe in reachable:
                res = sync_and_exec(
                    host_cfg,
                    args.worktree.resolve(),
                    args.subdir,
                    ["bash", "-c", QUALIFY_SCRIPT],
                    args.timeout,
                    key_path,
                )
                res["gpu_probe"] = probe["gpus"]
                suite_results.append(res)
                if res["exit_code"] != 0 and overall_rc == 0:
                    overall_rc = res["exit_code"]
            print(json.dumps(suite_results, indent=2))
            return overall_rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
