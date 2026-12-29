"""Read-only host telemetry for the Live Monitor. Independent of the ML pipeline."""

from __future__ import annotations

import platform
import threading
import time
from datetime import datetime, timezone

import psutil
from fastapi import APIRouter

router = APIRouter(tags=["telemetry"])

_MB = 1_000_000
_LOOPBACK = ("lo", "lo0", "Loopback Pseudo-Interface 1")
_lock = threading.Lock()
_prev: dict | None = None
_cache: dict | None = None
_processes: list[dict] = []
_processes_at = 0.0


def _counters() -> dict:
    disk = psutil.disk_io_counters()
    nics = [v for k, v in psutil.net_io_counters(pernic=True).items() if k not in _LOOPBACK]
    return {
        "at": time.monotonic(),
        "read": disk.read_bytes if disk else None,
        "write": disk.write_bytes if disk else None,
        "sent": sum(n.bytes_sent for n in nics),
        "recv": sum(n.bytes_recv for n in nics),
    }


def _rate(now: dict, before: dict, key: str) -> float | None:
    if now[key] is None or before[key] is None:
        return None
    seconds = max(now["at"] - before["at"], 1e-3)
    return round(max(now[key] - before[key], 0) / seconds / _MB, 3)


def _temperature() -> float | None:
    """CPU temperature where the OS exposes it (mainly Linux), otherwise None."""
    read = getattr(psutil, "sensors_temperatures", None)
    if read is None:
        return None
    try:
        sensors = read()
    except (OSError, RuntimeError):
        return None
    for name in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal"):
        values = [s.current for s in sensors.get(name, []) if s.current]
        if values:
            return round(max(values), 1)
    return None


def _top_processes(limit: int = 6) -> list[dict]:
    cores = psutil.cpu_count() or 1
    rows = []
    for proc in psutil.process_iter(["pid", "name", "memory_percent"]):
        if proc.info["pid"] == 0:
            continue
        try:
            cpu = proc.cpu_percent(None) / cores
        except psutil.Error:
            continue
        rows.append({
            "pid": proc.info["pid"],
            "name": proc.info["name"] or "unknown",
            "cpu_percent": round(cpu, 1),
            "memory_percent": round(proc.info["memory_percent"] or 0.0, 1),
        })
    rows.sort(key=lambda r: (r["cpu_percent"], r["memory_percent"]), reverse=True)
    return rows[:limit]


def _sample() -> dict:
    global _prev, _processes, _processes_at
    # Take a fresh short baseline on first use or after monitoring was idle.
    if _prev is None or time.monotonic() - _prev["at"] > 5:
        psutil.cpu_percent(None)
        _prev = _counters()
        time.sleep(0.25)

    cpu = psutil.cpu_percent(None)
    now = _counters()
    memory = psutil.virtual_memory()
    if now["at"] - _processes_at > 3:
        _processes = _top_processes()
        _processes_at = now["at"]

    data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": f"{platform.system()} {platform.release()}",
        "cpu_percent": cpu,
        "memory_percent": memory.percent,
        "memory_used_gb": round((memory.total - memory.available) / 1e9, 2),
        "memory_total_gb": round(memory.total / 1e9, 2),
        "disk_read_mbps": _rate(now, _prev, "read"),
        "disk_write_mbps": _rate(now, _prev, "write"),
        "net_up_mbps": _rate(now, _prev, "sent"),
        "net_down_mbps": _rate(now, _prev, "recv"),
        "temperature_c": _temperature(),
        "processes": _processes,
    }
    _prev = now
    return data


@router.get("/telemetry", summary="Live host telemetry")
def telemetry():
    """Current readings for the machine running this backend."""
    global _cache
    with _lock:
        # Several open tabs share one sample, so rates are not computed over tiny gaps.
        if _cache is None or time.monotonic() - _prev["at"] >= 0.5:
            _cache = _sample()
        return _cache
