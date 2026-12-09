"""System-side measurement helpers: machine info, a background resource sampler (RAM, CPU, GPU memory,
Pi temperature/power), a phase timeline, and parsing the Mac's powermetrics log (groups G, H, J)."""

import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import psutil


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def is_pi():
    return Path("/proc/device-tree/model").exists() and "Raspberry Pi" in Path("/proc/device-tree/model").read_text()


def system_info(cfg):
    import cv2
    import numpy as np
    import torch
    import ultralytics
    info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(), "os": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__, "numpy": np.__version__,
        "backend": cfg["backend"], "device": cfg.get("device", "cpu"), "imgsz": cfg.get("imgsz"), "conf": cfg.get("conf"),
        "cpu_cores": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "torch_threads": torch.get_num_threads(),
    }
    if platform.system() == "Darwin":
        info["cpu"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        info["model"] = _run(["sysctl", "-n", "hw.model"])
        batt = _run(["pmset", "-g", "batt"])
        info["power_source"] = "AC" if "AC Power" in batt else "battery"
        m = re.search(r"(\d+)%", batt)
        info["battery_pct"] = int(m.group(1)) if m else None
        info["low_power_mode"] = "lowpowermode         1" in _run(["pmset", "-g"])
    elif is_pi():
        info["model"] = Path("/proc/device-tree/model").read_text().strip("\x00")
        info["throttled_at_start"] = _run(["vcgencmd", "get_throttled"])
        info["temp_at_start"] = _run(["vcgencmd", "measure_temp"])
    try:
        info["git_commit"] = _run(["git", "rev-parse", "--short", "HEAD"]) or None
    except Exception:
        info["git_commit"] = None
    return info


def disk_footprint(root="."):
    """Group G6: sizes in MB of the things that must live on the device."""
    def du(p):
        p = Path(p)
        if not p.exists():
            return None
        if p.is_file():
            return round(p.stat().st_size / 2**20, 1)
        return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 1)
    root = Path(root)
    out = {"venv": du(root / ".venv"), "pi_kit": du(root / "runs/pi_kit"), "videos": du(root / "videos")}
    for w in sorted(root.glob("yolo26*.pt")):
        out[w.name] = du(w)
    for d in sorted((root / "models").glob("*")) if (root / "models").exists() else []:
        out[f"models/{d.name}"] = du(d)
    return out


def _pi_power_w():
    """Pi 5 total board power from the PMIC (sum of volts x amps over the rails), or None."""
    txt = _run(["vcgencmd", "pmic_read_adc"])
    if not txt:
        return None
    amps, volts = {}, {}
    for line in txt.splitlines():
        m = re.match(r"\s*(\S+)_([AV])\s+\w+\(\d+\)=([\d.]+)", line)
        if m:
            (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
    return round(sum(a * volts[k] for k, a in amps.items() if k in volts), 3) if amps else None


class Sampler(threading.Thread):
    """Samples resources every `interval` seconds in the background, tagged with the current phase."""

    def __init__(self, out_path, interval=0.5, mps=False):
        super().__init__(daemon=True)
        self.out = open(out_path, "a")
        self.interval, self.mps, self.pi = interval, mps, is_pi()
        self.phase = "idle"
        self.proc = psutil.Process()
        self._halt = threading.Event()
        psutil.cpu_percent(None)

    def run(self):
        while not self._halt.is_set():
            row = {"t": time.time(), "phase": self.phase,
                   "rss_mb": round(self.proc.memory_info().rss / 2**20, 1),
                   "cpu_pct": psutil.cpu_percent(None), "per_core": psutil.cpu_percent(None, percpu=True),
                   "sys_mem_used_mb": round(psutil.virtual_memory().used / 2**20),
                   "swap_used_mb": round(psutil.swap_memory().used / 2**20)}
            if self.mps:
                try:
                    import torch
                    row["mps_alloc_mb"] = round(torch.mps.current_allocated_memory() / 2**20, 1)
                    row["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 2**20, 1)
                except Exception:
                    pass
            if self.pi:
                t = _run(["vcgencmd", "measure_temp"])
                m = re.search(r"([\d.]+)", t)
                row["temp_c"] = float(m.group(1)) if m else None
                row["throttled"] = _run(["vcgencmd", "get_throttled"]).split("=")[-1]
                row["power_w"] = _pi_power_w()
                fan = Path("/sys/devices/platform/cooling_fan")
                rpm = list(fan.glob("hwmon/*/fan1_input")) if fan.exists() else []
                row["fan_rpm"] = int(rpm[0].read_text()) if rpm else None
            self.out.write(json.dumps(row) + "\n")
            self.out.flush()
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join(timeout=5)
        self.out.close()


class Timeline:
    """Records when each phase starts and ends (wall-clock), so power logs can be matched to phases."""

    def __init__(self, path, sampler=None):
        self.path, self.sampler = Path(path), sampler

    @contextmanager
    def phase(self, name, **meta):
        start = time.time()
        if self.sampler:
            self.sampler.phase = name
        print(f"[{datetime.now():%H:%M:%S}] >> {name}", flush=True)
        try:
            yield
        finally:
            end = time.time()
            with open(self.path, "a") as f:
                f.write(json.dumps({"phase": name, "start": start, "end": end, **meta}) + "\n")
            if self.sampler:
                self.sampler.phase = "between"
            print(f"[{datetime.now():%H:%M:%S}] << {name} ({end - start:.0f} s)", flush=True)


def load_jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def summarize_samples(samples, timeline):
    """Per-phase averages/peaks of the sampled resources."""
    import numpy as np
    out = {}
    for ph in timeline:
        rows = [r for r in samples if ph["start"] <= r["t"] <= ph["end"]]
        if not rows:
            continue
        s = {"seconds": round(ph["end"] - ph["start"], 1), "samples": len(rows)}
        for k in ("rss_mb", "cpu_pct", "sys_mem_used_mb", "swap_used_mb", "mps_alloc_mb", "mps_driver_mb",
                  "temp_c", "power_w", "fan_rpm"):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                s[k] = {"mean": round(float(np.mean(v)), 2), "max": round(float(np.max(v)), 2)}
        cores = [r["per_core"] for r in rows if r.get("per_core")]
        if cores:
            s["per_core_mean_pct"] = [round(float(x), 1) for x in np.mean(cores, 0)]
        if ph.get("items") and "power_w" in s:          # Pi: board power from the PMIC
            s["energy_j_per_item"] = round(s["power_w"]["mean"] * (ph["end"] - ph["start"]) / ph["items"], 4)
        thr = {r.get("throttled") for r in rows if r.get("throttled")}
        if thr:
            s["throttled_flags"] = sorted(thr)
        out[ph["phase"]] = s
    return out


def parse_powermetrics(path):
    """Mac `powermetrics --samplers cpu_power,gpu_power,thermal` text log -> list of samples
    {t, cpu_w, gpu_w, ane_w, combined_w, gpu_busy_pct, pressure}."""
    p = Path(path)
    if not p.exists():
        return []
    rows, cur = [], None
    for line in p.read_text(errors="ignore").splitlines():
        m = re.match(r"\*\*\* Sampled system activity \((.+?)\) \((\d+\.?\d*)ms elapsed\)", line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"t": datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()}
            continue
        if cur is None:
            continue
        for key, pat in (("cpu_w", r"^CPU Power: (\d+) mW"), ("gpu_w", r"^GPU Power: (\d+) mW"),
                         ("ane_w", r"^ANE Power: (\d+) mW"), ("combined_w", r"^Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW")):
            m = re.match(pat, line)
            if m:
                cur[key] = int(m.group(1)) / 1000
        m = re.match(r"^GPU HW active residency:\s+([\d.]+)%", line)
        if m:
            cur["gpu_busy_pct"] = float(m.group(1))
        m = re.match(r"^Current pressure level: (\w+)", line)
        if m:
            cur["pressure"] = m.group(1)
    if cur:
        rows.append(cur)
    return rows


def power_by_phase(power_rows, timeline, counts=None):
    """Average watts per phase and energy per image/frame where the phase's item count is known."""
    import numpy as np
    out = {}
    idle = None
    for ph in timeline:
        rows = [r for r in power_rows if ph["start"] <= r["t"] <= ph["end"]]
        if not rows:
            continue
        s = {"samples": len(rows)}
        for k in ("cpu_w", "gpu_w", "ane_w", "combined_w", "gpu_busy_pct"):
            v = [r[k] for r in rows if k in r]
            if v:
                s[k] = round(float(np.mean(v)), 3)
        press = [r["pressure"] for r in rows if "pressure" in r]
        if press:
            order = ["Nominal", "Moderate", "Fair", "Heavy", "Serious", "Trapping", "Critical", "Sleeping"]
            s["pressure_worst"] = max(press, key=lambda p: order.index(p) if p in order else 0)
        n_items = ph.get("items")
        if n_items and "combined_w" in s:
            dur = ph["end"] - ph["start"]
            s["energy_j_total"] = round(s["combined_w"] * dur, 1)
            s["energy_j_per_item"] = round(s["combined_w"] * dur / n_items, 4)
        if ph["phase"] == "idle_baseline":
            idle = s.get("combined_w")
        out[ph["phase"]] = s
    if idle is not None:
        for s in out.values():
            if "combined_w" in s:
                s["above_idle_w"] = round(s["combined_w"] - idle, 3)
    return out
