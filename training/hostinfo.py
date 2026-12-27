"""Chip, memory and package versions of the machine a benchmark ran on (macOS or Linux)."""

from __future__ import annotations

import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _cpu() -> str:
    if platform.system() == "Darwin":
        return _sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def host_info() -> dict:
    vers = {}
    for p in ("mlx", "mlx-lm", "llguidance", "sglang", "torch", "transformers"):
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            pass
    return {
        "system": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "gpu": _sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader"]),
        "virtual_machine": _sh(["sysctl", "-n", "kern.hv_vmm_present"]) == "1",
        "software": vers,
    }
