#!/usr/bin/env python3
"""Kaggle in-kernel telemetry reporter.

Drop this file into a Kaggle notebook/script environment, or copy the
`start_telemetry()` call into your notebook. It periodically samples CPU, RAM,
disk, and GPU metrics and:
  1. prints a compact `[KAGGLE_TELEMETRY] {...}` line to stdout (captured in logs)
  2. appends JSON lines to /kaggle/working/telemetry.jsonl (downloadable output)

Usage inside a Kaggle notebook:
    !cp /kaggle/input/your-dataset/kaggle_telemetry.py .  # or paste contents
    import kaggle_telemetry; kaggle_telemetry.start_telemetry(interval=15)

Or run as a background process in a script kernel:
    import subprocess, sys
    subprocess.Popen([sys.executable, "kaggle_telemetry.py", "--interval", "15"])

Dependencies: stdlib only; uses `psutil` if available, falls back to /proc.
GPU metrics use `nvidia-smi` when present.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_proc_meminfo():
    info = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts:
                        try:
                            # kB
                            info[k] = int(parts[0]) * 1024
                        except ValueError:
                            pass
    except Exception:
        return None
    if not info:
        return None
    total = info.get("MemTotal")
    avail = info.get("MemAvailable")
    if total is None or avail is None:
        return None
    used = total - avail
    return {
        "ram_total_bytes": total,
        "ram_used_bytes": used,
        "ram_available_bytes": avail,
        "ram_percent": round(used / total * 100, 2) if total else None,
    }


def _read_proc_cpu_percent(prev):
    """Return (percent, state). Uses /proc/stat delta."""
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            line = f.readline()
        parts = line.split()
        if parts[0] != "cpu":
            return None, prev
        vals = list(map(int, parts[1:]))
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        if not prev:
            return None, {"idle": idle, "total": total}
        didle = idle - prev["idle"]
        dtotal = total - prev["total"]
        pct = round((1 - didle / dtotal) * 100, 2) if dtotal > 0 else None
        return pct, {"idle": idle, "total": total}
    except Exception:
        return None, prev


def _cpu_ram_disk():
    data = {}
    # CPU/RAM via psutil if available
    psutil = None
    try:
        import psutil as _psutil  # type: ignore

        psutil = _psutil
    except Exception:
        pass

    if psutil:
        try:
            data["cpu_percent"] = psutil.cpu_percent(interval=None)
            data["cpu_count"] = psutil.cpu_count(logical=True)
            vm = psutil.virtual_memory()
            data["ram_total_bytes"] = vm.total
            data["ram_used_bytes"] = vm.used
            data["ram_available_bytes"] = vm.available
            data["ram_percent"] = vm.percent
        except Exception:
            pass
    else:
        mi = _read_proc_meminfo()
        if mi:
            data.update(mi)
        try:
            data["cpu_count"] = os.cpu_count()
        except Exception:
            pass

    try:
        du = shutil.disk_usage("/kaggle/working" if os.path.exists("/kaggle/working") else os.getcwd())
        data["disk_total_bytes"] = du.total
        data["disk_used_bytes"] = du.used
        data["disk_free_bytes"] = du.free
        data["disk_percent"] = round(du.used / du.total * 100, 2) if du.total else None
    except Exception:
        pass

    try:
        la = os.getloadavg()
        data["loadavg_1_5_15"] = [round(x, 3) for x in la]
    except Exception:
        pass
    return data


def _gpu_metrics():
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    q = [
        nvidia_smi,
        "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(q, text=True, stderr=subprocess.DEVNULL, timeout=10)
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        def _f(v):
            try:
                if v.lower() in {"n/a", "[not supported]", ""}:
                    return None
                return float(v)
            except Exception:
                return None
        gpus.append({
            "index": int(float(parts[0])) if _f(parts[0]) is not None else parts[0],
            "name": parts[1],
            "util_gpu_percent": _f(parts[2]),
            "util_mem_percent": _f(parts[3]),
            "mem_used_mb": _f(parts[4]),
            "mem_total_mb": _f(parts[5]),
            "temp_c": _f(parts[6]) if len(parts) > 6 else None,
            "power_w": _f(parts[7]) if len(parts) > 7 else None,
            "power_limit_w": _f(parts[8]) if len(parts) > 8 else None,
        })
    return gpus


def sample(prev_cpu_state=None):
    data = {
        "ts": _now_iso(),
        "pid": os.getpid(),
        "host": platform.node(),
    }
    data.update(_cpu_ram_disk())
    # fill cpu_percent from /proc if psutil missing
    if data.get("cpu_percent") is None:
        pct, state = _read_proc_cpu_percent(prev_cpu_state)
        data["cpu_percent"] = pct
        data["_cpu_state"] = state
    else:
        _, state = _read_proc_cpu_percent(prev_cpu_state)
        data["_cpu_state"] = state
    gpus = _gpu_metrics()
    if gpus:
        data["gpus"] = gpus
    return data


class TelemetryReporter:
    def __init__(self, interval=15, out_path=None, prefix="[KAGGLE_TELEMETRY]", to_stdout=True):
        self.interval = max(2, int(interval))
        self.out_path = out_path or self._default_out_path()
        self.prefix = prefix
        self.to_stdout = to_stdout
        self._stop = threading.Event()
        self._thread = None
        self._cpu_state = None

    @staticmethod
    def _default_out_path():
        if os.path.isdir("/kaggle/working"):
            return "/kaggle/working/telemetry.jsonl"
        return os.path.join(os.getcwd(), "telemetry.jsonl")

    def _emit(self, payload):
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if self.to_stdout:
            print(f"{self.prefix} {line}", flush=True)
        try:
            os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as e:
            if self.to_stdout:
                print(f"{self.prefix} {{\"ts\":\"{_now_iso()}\",\"error\":\"write_failed:{e}\"}}", flush=True)

    def _loop(self):
        # prime cpu percent
        payload = sample(self._cpu_state)
        self._cpu_state = payload.pop("_cpu_state", self._cpu_state)
        self._emit(payload)
        while not self._stop.wait(self.interval):
            payload = sample(self._cpu_state)
            self._cpu_state = payload.pop("_cpu_state", self._cpu_state)
            self._emit(payload)

    def start(self):
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="kaggle-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=5):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def run_forever(self):
        self.start()
        try:
            while self._thread and self._thread.is_alive():
                self._thread.join(timeout=1)
        except KeyboardInterrupt:
            self.stop()


def start_telemetry(interval=15, out_path=None, to_stdout=True):
    """Start telemetry in a background daemon thread. Returns reporter."""
    r = TelemetryReporter(interval=interval, out_path=out_path, to_stdout=to_stdout)
    return r.start()


def main():
    ap = argparse.ArgumentParser(description="Kaggle in-kernel telemetry reporter")
    ap.add_argument("--interval", type=int, default=15, help="Sampling interval in seconds")
    ap.add_argument("--out", default=None, help="Output JSONL path (default: /kaggle/working/telemetry.jsonl)")
    ap.add_argument("--no-stdout", action="store_true", help="Do not print telemetry to stdout")
    args = ap.parse_args()
    TelemetryReporter(interval=args.interval, out_path=args.out, to_stdout=not args.no_stdout).run_forever()


if __name__ == "__main__":
    main()
