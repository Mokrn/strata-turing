"""Lightweight, read-only telemetry collector for the Strata-Ampere port 8080 dashboard.

Zero external dependencies (Python stdlib only), TTL-cached (1.5s GPU/log, 15s dmesg, 30s PCIe)
so multiple open browser tabs add negligible CPU load and zero GPU/inference overhead.
Never reads or exposes API keys, prompt text, or model output text.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}
_CACHE_TS: dict[str, float] = {}

_MRRS_REV = {0: 128, 1: 256, 2: 512, 3: 1024, 4: 2048, 5: 4096}

_RE_PROMPT = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)"
)
_RE_EXPERT = re.compile(
    r"strata serve: decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)"
    r"(?:; \d+ more read by the GPU over PCIe or from another GPU \(([\d.]+)%)?"
)
_RE_KV = re.compile(
    r"strata serve: KV streaming: ([\d.]+)% of \d+ block reads hit VRAM, ([\d.]+) MiB read from RAM"
)
_RE_SUFFIX = re.compile(
    r"strata serve: suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted"
    r"(?:\s*\(df2 deferred (\d+) rounds, fallback (\d+)\))?"
)
_RE_CHAIN = re.compile(
    r"strata serve: lookup chain: (\d+) of (\d+) windows, (\d+) of (\d+) chained drafts accepted"
)
_RE_PARKED = re.compile(
    r"strata serve: conversation cache: parked (\d+) tokens.*? in ([\d.]+) ms; "
    r"parked=(\d+) bytes=(\d+) evictions=(\d+) snapshot_bytes=(\d+) reused_kv_bytes=(\d+)"
)
_RE_RESTORED = re.compile(
    r"strata serve: conversation cache: restored (\d+) tokens \(([^)]+)\) in ([\d.]+) ms; "
    r"parked=(\d+) bytes=(\d+)"
)
_RE_ROLLING = re.compile(
    r"strata serve: persistent rolling suffix cache ON \(capacity (\d+) tokens, min_match (\d+)\)"
)
_RE_LOOKUP_MAX = re.compile(
    r"strata serve: --lookup-max-t (\d+): MTP windows up to (\d+) tokens, window sizes ([0-9,]+)"
)
# v2.0 feature log contracts
_RE_LOOP_ADAPTER = re.compile(
    r"strata generate: loop adapter loaded \((.+?)\)(?:\s+from\s|$)"
)
_RE_LOOP_T = re.compile(r"\bT=(\d+)\b")
_RE_LOOP_CORE = re.compile(r"\bcore=(\[\d+,\d+\))")
_RE_LOOP_CD_OMEGA = re.compile(r"\bcd_omega=(-?[\d.]+)")
_RE_LOOP_CD_THINKING = re.compile(r"\bcd_thinking=([01])(?:\([^)]*\))?")
_RE_LOOP_TP = re.compile(r"\btp=(\d+)\b")
_RE_LOOP_W = re.compile(r"\bw=([A-Za-z0-9_]+)\b")
_RE_LOOP_VRAM = re.compile(r"\bvram=([\d.]+)MiB\b")
_RE_LOOP_DIRECT_T1 = re.compile(
    r"(?:\[strata\]\s+loop_direct_t1\b|\bloop_direct_t1=1\b|--loop-direct-t1\b)"
)
_RE_LOOP_THINK_ONLY = re.compile(
    r"(?:\bloop_think_only=1\b|--loop-think-only\b)"
)
_RE_LOOP_PROFILE_WEIGHT = re.compile(
    r"strata generate: loop profile weight \(T=(\d+),\s*core\s+(\[\d+,\d+\))\):\s*"
    r"top-\d+ core experts (\d+) -> (\d+)"
)
_RE_TP_COMM = re.compile(
    r"strata tp_comm: NVLink/P2P (enabled|off(?:\s*\([^)]*\))?)\s*\(([^)]+)\)"
)
_RE_TP_BAR1 = re.compile(r"\bbar1=(\d+)(?:/(\d+))?MiB\b")
_RE_TP_VMM_PIPE = re.compile(r"\bvmm_pipe=(\d+)MiB\b")
_RE_PREWARM = re.compile(
    r"strata serve: prefill pre-warm: (\d+) prompt tok -> (\d+) hot experts promoted"
    r"(?:\s*\(GPU0 (\d+), GPU1 (\d+)\))?\s+in ([\d.]+) ms"
)
_RE_LEARNED_LOAD = re.compile(
    r"strata generate: loaded learned expert profile\b"
)
_RE_PROFILE_SAVE = re.compile(
    r"strata serve: expert profile saved to .+\(([^)]+)\)\s*$"
)
_RE_SPILL_READY = re.compile(
    r"strata serve: conversation spill: ready \("
    r"dir=([^,)]+),\s*budget=([\d.]+)\s*MiB,\s*entries=(\d+),\s*used=([\d.]+)\s*MiB"
    r"\)"
)
_RE_SPILL_OUT = re.compile(
    r"strata serve: conversation spill: spilled (\d+) tokens.*? in ([\d.]+) ms;\s*"
    r"entries=(\d+)\s+used=([\d.]+)\s*MiB(?:\s+budget=([\d.]+)\s*MiB)?"
)
_RE_SPILL_RESTORE = re.compile(
    r"strata serve: conversation spill: restored (\d+) tokens \(([^)]+)\) in ([\d.]+) ms;\s*"
    r"entries=(\d+)\s+used=([\d.]+)\s*MiB(?:\s+budget=([\d.]+)\s*MiB)?"
)


def _cached(key: str, ttl: float, fn):
    now = time.monotonic()
    with _LOCK:
        if key in _CACHE and (now - _CACHE_TS.get(key, 0.0)) < ttl:
            return _CACHE[key]
    val = fn()
    with _LOCK:
        _CACHE[key] = val
        _CACHE_TS[key] = time.monotonic()
    return val


def _read_pcie_mrrs() -> list[dict[str, Any]]:
    out_list: list[dict[str, Any]] = []
    try:
        lspci = subprocess.check_output(["lspci", "-D"], text=True, timeout=2.0)
    except Exception:
        return out_list
    for ln in lspci.splitlines():
        if "NVIDIA" in ln and ("VGA" in ln or "3D" in ln):
            bdf = ln.split()[0]
            mrrs = -1
            devctl = ""
            try:
                devctl = subprocess.check_output(
                    ["setpci", "-s", bdf, "CAP_EXP+0x08.w"], text=True, timeout=1.5
                ).strip()
                mrrs = _MRRS_REV.get((int(devctl, 16) >> 12) & 7, -1)
            except Exception:
                pass
            bar1_mib = 0
            try:
                res_path = f"/sys/bus/pci/devices/{bdf.lower()}/resource"
                with open(res_path, "r", encoding="utf-8") as rf:
                    lines = rf.readlines()
                if len(lines) >= 2:
                    parts = lines[1].split()
                    if len(parts) >= 2:
                        start = int(parts[0], 16)
                        end = int(parts[1], 16)
                        if end > start:
                            bar1_mib = (end - start + 1) >> 20
            except Exception:
                pass
            out_list.append({"bdf": bdf, "devctl": devctl, "mrrs_bytes": mrrs, "bar1_mib": bar1_mib})
    return out_list


def _read_gpus() -> list[dict[str, Any]]:
    mrrs_info = _cached("pcie_mrrs", 30.0, _read_pcie_mrrs)
    fields = (
        "index,name,temperature.gpu,power.draw,power.limit,"
        "clocks.current.graphics,clocks.current.memory,utilization.gpu,"
        "memory.used,memory.free,memory.total,pcie.link.gen.current,pcie.link.width.current"
    )
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.5,
        )
    except Exception:
        return []
    gpus: list[dict[str, Any]] = []
    for pos, ln in enumerate(raw.strip().splitlines()):
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 13:
            continue
        def _flt(s, d=0.0):
            try:
                return float(s)
            except Exception:
                return d
        def _int(s, d=0):
            try:
                return int(float(s))
            except Exception:
                return d
        m = mrrs_info[pos] if pos < len(mrrs_info) else {}
        mem_used = _int(parts[8])
        mem_free = _int(parts[9])
        mem_tot = max(_int(parts[10]), 1)
        gpus.append({
            "index": _int(parts[0], pos),
            "name": parts[1],
            "temp_c": _int(parts[2]),
            "power_w": round(_flt(parts[3]), 1),
            "power_limit_w": round(_flt(parts[4]), 0),
            "clock_sm_mhz": _int(parts[5]),
            "clock_mem_mhz": _int(parts[6]),
            "util_pct": _int(parts[7]),
            "vram_used_mib": mem_used,
            "vram_free_mib": mem_free,
            "vram_total_mib": mem_tot,
            "vram_pct": round(100.0 * mem_used / mem_tot, 1),
            "pcie_gen": _int(parts[11]),
            "pcie_width": _int(parts[12]),
            "pcie_bdf": m.get("bdf", ""),
            "pcie_mrrs_bytes": m.get("mrrs_bytes", -1),
            "bar1_mib": m.get("bar1_mib", 0),
        })
    return gpus


def _read_dmesg_health() -> dict[str, Any]:
    xid = 0
    aer = 0
    oom = 0
    try:
        out = subprocess.check_output(["dmesg"], text=True, timeout=2.0, errors="ignore")
        for ln in out.splitlines():
            low = ln.lower()
            if "nvrm: xid" in low:
                xid += 1
            if "pcie bus error" in low or "aer: uncorrected" in low or "aer: corrected" in low:
                aer += 1
            if "out of memory: killed process" in low:
                oom += 1
    except Exception:
        return {"xid": -1, "aer": -1, "oom": -1, "healthy": True}
    return {"xid": xid, "aer": aer, "oom": oom, "healthy": (xid == 0 and aer == 0 and oom == 0)}


def _read_host() -> dict[str, Any]:
    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    mem_total_kb = int(ln.split()[1])
                elif ln.startswith("MemAvailable:"):
                    mem_avail_kb = int(ln.split()[1])
    except Exception:
        pass
    mem_total_gib = round(mem_total_kb / (1024 * 1024), 1)
    mem_avail_gib = round(mem_avail_kb / (1024 * 1024), 1)
    mem_used_gib = round(max(mem_total_gib - mem_avail_gib, 0.0), 1)

    load1, load5, load15 = 0.0, 0.0, 0.0
    try:
        with open("/proc/loadavg", "r", encoding="utf-8") as f:
            ps = f.read().split()
            load1, load5, load15 = float(ps[0]), float(ps[1]), float(ps[2])
    except Exception:
        pass

    uptime_s = 0.0
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            uptime_s = float(f.read().split()[0])
    except Exception:
        pass

    thp = "unknown"
    try:
        raw = Path("/sys/kernel/mm/transparent_hugepage/defrag").read_text(encoding="utf-8").strip()
        m = re.search(r"\[([^\]]+)\]", raw)
        thp = m.group(1) if m else raw
    except Exception:
        pass

    return {
        "cpu_count": os.cpu_count() or 0,
        "load": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "ram_total_gib": mem_total_gib,
        "ram_used_gib": mem_used_gib,
        "ram_avail_gib": mem_avail_gib,
        "ram_pct": round(100.0 * mem_used_gib / mem_total_gib, 1) if mem_total_gib > 0 else 0.0,
        "uptime_s": int(uptime_s),
        "thp_defrag": thp,
    }


def _default_v2_features() -> dict[str, Any]:
    return {
        "loop": {
            "loaded": False,
            "passes": 1,
            "core_range": "",
            "cd_omega": 0.0,
            "cd_thinking": False,
            "vram_mib": 0.0,
            "dtype": "",
            "tp": 0,
            "core_experts_before": 0,
            "core_experts_after": 0,
            "direct_t1": False,
            "think_only": False,
        },
        "p2p": {
            "enabled": False,
            "mode": "",
            "bar1_mib": 0,
            "vmm_pipe_mib": 0,
        },
        "profile": {
            "loaded_learned": False,
            "last_saved_reason": "",
            "saves_count": 0,
            "prewarm_promoted": 0,
            "prewarm_gpu0": 0,
            "prewarm_gpu1": 0,
            "prewarm_ms": 0.0,
        },
        "suffix_defer": {
            "deferred_rounds": 0,
            "fallback_rounds": 0,
        },
        "spill": {
            "enabled": False,
            "dir": "",
            "entries": 0,
            "used_mib": 0,
            "budget_mib": 0,
            "spills_count": 0,
            "restores_count": 0,
            "last_ms": 0.0,
        },
    }


def _num_mib(raw: str) -> int | float:
    return int(raw) if raw.isdigit() else round(float(raw), 1)


def _parse_engine_log(log_path: str | None) -> dict[str, Any]:
    res: dict[str, Any] = {
        "requests": [],
        "conv_cache": {
            "parked_count": 0,
            "parked_mib": 0.0,
            "last_park_ms": None,
            "last_restore_ms": None,
            "last_restore_tokens": 0,
            "last_restore_mode": "",
            "last_reused_kv_mib": 0.0,
            "evictions": 0,
        },
        "features": {
            "rolling_suffix_cap": 0,
            "lookup_max_t": 0,
            "window_sizes": "",
        },
        "v2_features": _default_v2_features(),
        "summary": {
            "latest_decode_tps": 0.0,
            "avg_decode_tps": 0.0,
            "peak_decode_tps": 0.0,
            "latest_prefill_tps": 0.0,
            "avg_expert_hit_pct": 0.0,
            "avg_draft_accept_pct": 0.0,
            "avg_suffix_accept_pct": 0.0,
            "avg_kv_hit_pct": 0.0,
            "avg_reuse_pct": 0.0,
            "total_generated": 0,
            "request_count": 0,
        },
    }
    if not log_path or not os.path.isfile(log_path):
        return res

    head_text = ""
    try:
        sz = os.path.getsize(log_path)
        read_bytes = min(sz, 320 * 1024)
        with open(log_path, "rb") as f:
            if sz > read_bytes:
                head_bytes = min(64 * 1024, sz - read_bytes)
                if head_bytes > 0:
                    head_text = f.read(head_bytes).decode("utf-8", errors="ignore")
                f.seek(sz - read_bytes)
                f.readline()
            text = f.read().decode("utf-8", errors="ignore")
    except Exception:
        return res

    reqs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    conv = res["conv_cache"]
    feats = res["features"]
    v2 = res["v2_features"]
    v2_loop = v2["loop"]
    v2_p2p = v2["p2p"]
    v2_prof = v2["profile"]
    v2_defer = v2["suffix_defer"]
    v2_spill = v2["spill"]

    def _parse_startup_line(ln: str) -> bool:
        if "strata generate:" in ln:
            m = _RE_LOOP_ADAPTER.search(ln)
            if m:
                inner = m.group(1)
                v2_loop["loaded"] = True
                mt = _RE_LOOP_T.search(inner)
                v2_loop["passes"] = int(mt.group(1)) if mt else 2
                mc = _RE_LOOP_CORE.search(inner)
                v2_loop["core_range"] = mc.group(1) if mc else ""
                mo = _RE_LOOP_CD_OMEGA.search(inner)
                v2_loop["cd_omega"] = round(float(mo.group(1)), 3) if mo else 0.0
                mct = _RE_LOOP_CD_THINKING.search(inner)
                v2_loop["cd_thinking"] = bool(mct and mct.group(1) == "1")
                mtp = _RE_LOOP_TP.search(inner)
                v2_loop["tp"] = int(mtp.group(1)) if mtp else 1
                mw = _RE_LOOP_W.search(inner)
                v2_loop["dtype"] = mw.group(1) if mw else ""
                mv = _RE_LOOP_VRAM.search(inner)
                v2_loop["vram_mib"] = round(float(mv.group(1)), 1) if mv else 0.0
                return True
            m = _RE_LOOP_PROFILE_WEIGHT.search(ln)
            if m:
                if v2_loop["passes"] <= 1:
                    v2_loop["passes"] = int(m.group(1))
                if not v2_loop["core_range"]:
                    v2_loop["core_range"] = m.group(2)
                v2_loop["core_experts_before"] = int(m.group(3))
                v2_loop["core_experts_after"] = int(m.group(4))
                return True
            if _RE_LEARNED_LOAD.search(ln):
                v2_prof["loaded_learned"] = True
                return True
            return False

        if "strata tp_comm:" in ln:
            m = _RE_TP_COMM.search(ln)
            if m:
                v2_p2p["enabled"] = m.group(1).startswith("enabled")
                inner = m.group(2)
                v2_p2p["mode"] = inner.split(",")[0].strip()
                mb = _RE_TP_BAR1.search(inner)
                if mb:
                    b0 = int(mb.group(1))
                    b1 = int(mb.group(2)) if mb.group(2) else b0
                    v2_p2p["bar1_mib"] = min(b0, b1)
                else:
                    v2_p2p["bar1_mib"] = 0
                mv = _RE_TP_VMM_PIPE.search(inner)
                v2_p2p["vmm_pipe_mib"] = int(mv.group(1)) if mv else 0
                return True
            return False

        if "strata serve:" in ln:
            m = _RE_ROLLING.search(ln)
            if m:
                feats["rolling_suffix_cap"] = int(m.group(1))
                return True
            m = _RE_LOOKUP_MAX.search(ln)
            if m:
                feats["lookup_max_t"] = int(m.group(1))
                feats["window_sizes"] = m.group(3)
                return True
            m = _RE_SPILL_READY.search(ln)
            if m:
                v2_spill["enabled"] = True
                v2_spill["dir"] = m.group(1).strip()
                v2_spill["budget_mib"] = _num_mib(m.group(2))
                v2_spill["entries"] = int(m.group(3))
                v2_spill["used_mib"] = _num_mib(m.group(4))
                return True

        matched_flag = False
        if "loop_direct_t1" in ln or "--loop-direct-t1" in ln:
            if _RE_LOOP_DIRECT_T1.search(ln):
                v2_loop["direct_t1"] = True
                matched_flag = True
        if "loop_think_only" in ln or "--loop-think-only" in ln:
            if _RE_LOOP_THINK_ONLY.search(ln):
                v2_loop["think_only"] = True
                matched_flag = True
        return matched_flag

    if head_text:
        for ln in head_text.splitlines():
            _parse_startup_line(ln)

    for ln in text.splitlines():
        if _parse_startup_line(ln):
            continue
        if "strata serve:" not in ln:
            continue
        m = _RE_PREWARM.search(ln)
        if m:
            v2_prof["prewarm_promoted"] = int(m.group(2))
            v2_prof["prewarm_gpu0"] = int(m.group(3)) if m.group(3) is not None else 0
            v2_prof["prewarm_gpu1"] = int(m.group(4)) if m.group(4) is not None else 0
            v2_prof["prewarm_ms"] = round(float(m.group(5)), 1)
            continue
        m = _RE_PROFILE_SAVE.search(ln)
        if m:
            v2_prof["last_saved_reason"] = m.group(1).strip()
            v2_prof["saves_count"] += 1
            continue
        m = _RE_SPILL_OUT.search(ln)
        if m:
            v2_spill["enabled"] = True
            v2_spill["last_ms"] = round(float(m.group(2)), 1)
            v2_spill["entries"] = int(m.group(3))
            v2_spill["used_mib"] = _num_mib(m.group(4))
            if m.group(5) is not None:
                v2_spill["budget_mib"] = _num_mib(m.group(5))
            v2_spill["spills_count"] += 1
            continue
        m = _RE_SPILL_RESTORE.search(ln)
        if m:
            v2_spill["enabled"] = True
            v2_spill["last_ms"] = round(float(m.group(3)), 1)
            v2_spill["entries"] = int(m.group(4))
            v2_spill["used_mib"] = _num_mib(m.group(5))
            if m.group(6) is not None:
                v2_spill["budget_mib"] = _num_mib(m.group(6))
            v2_spill["restores_count"] += 1
            continue
        m = _RE_PARKED.search(ln)
        if m:
            conv["parked_count"] = int(m.group(3))
            conv["parked_mib"] = round(int(m.group(4)) / (1024 * 1024), 1)
            conv["last_park_ms"] = round(float(m.group(2)), 1)
            conv["evictions"] = int(m.group(5))
            conv["last_reused_kv_mib"] = round(int(m.group(7)) / (1024 * 1024), 1)
            continue
        m = _RE_RESTORED.search(ln)
        if m:
            conv["last_restore_tokens"] = int(m.group(1))
            conv["last_restore_mode"] = m.group(2)
            conv["last_restore_ms"] = round(float(m.group(3)), 1)
            conv["parked_count"] = int(m.group(4))
            conv["parked_mib"] = round(int(m.group(5)) / (1024 * 1024), 1)
            continue
        m = _RE_PROMPT.search(ln)
        if m:
            pt = int(m.group(1))
            reused = int(m.group(2))
            read_n = int(m.group(3))
            p_ms = float(m.group(4))
            p_tps = float(m.group(5))
            gen = int(m.group(6))
            d_ms = float(m.group(7))
            d_tps = float(m.group(8))
            d_acc = int(m.group(9))
            d_off = int(m.group(10))
            cur = {
                "prompt_tokens": pt,
                "reused_tokens": reused,
                "reuse_pct": round(100.0 * reused / pt, 1) if pt > 0 else 0.0,
                "read_tokens": read_n,
                "prompt_ms": round(p_ms, 1),
                "prefill_tps": round(p_tps, 1),
                "generated": gen,
                "decode_ms": round(d_ms, 1),
                "decode_tps": round(d_tps, 1),
                "draft_accept_pct": round(100.0 * d_acc / d_off, 1) if d_off > 0 else 0.0,
                "expert_hit_pct": None,
                "pcie_offload_pct": None,
                "combined_vram_hit_pct": None,
                "cpu_cold_miss_pct": None,
                "kv_hit_pct": None,
                "suffix_windows": 0,
                "suffix_ok": 0,
                "suffix_drafts": 0,
                "chain_windows": 0,
                "chain_ok": 0,
                "chain_drafts": 0,
            }
            reqs.append(cur)
            continue
        m = _RE_SUFFIX.search(ln)
        if m:
            if cur is not None:
                cur["suffix_windows"] = int(m.group(1))
                cur["suffix_ok"] = int(m.group(2))
                cur["suffix_drafts"] = int(m.group(3))
            if m.group(4) is not None:
                v2_defer["deferred_rounds"] += int(m.group(4))
                v2_defer["fallback_rounds"] += int(m.group(5))
            continue
        if cur is None:
            continue
        m = _RE_EXPERT.search(ln)
        if m:
            g0_pct = round(float(m.group(1)), 1)
            off_pct = round(float(m.group(4)), 1) if m.group(4) else 0.0
            cur["expert_hit_pct"] = g0_pct
            cur["pcie_offload_pct"] = off_pct
            # Under TP=2 (--pcie-frac 0), off_pct is GPU1 VRAM share of all routed experts, and
            # g0_pct is GPU0/(GPU0+CPU), so true dual-GPU VRAM hit rate = off + g0*(1-off).
            if v2_p2p["enabled"]:
                comb = min(100.0, max(0.0, off_pct + g0_pct * (100.0 - off_pct) / 100.0))
                cur["combined_vram_hit_pct"] = round(comb, 1)
                cur["cpu_cold_miss_pct"] = round(max(0.0, 100.0 - comb), 1)
            else:
                cur["combined_vram_hit_pct"] = g0_pct
                cur["cpu_cold_miss_pct"] = round(max(0.0, 100.0 - g0_pct), 1)
            continue
        m = _RE_KV.search(ln)
        if m:
            cur["kv_hit_pct"] = round(float(m.group(1)), 2)
            continue
        m = _RE_CHAIN.search(ln)
        if m:
            cur["chain_windows"] = int(m.group(1))
            cur["chain_ok"] = int(m.group(3))
            cur["chain_drafts"] = int(m.group(4))
            continue

    recent = reqs[-30:]
    res["requests"] = list(reversed(recent[-16:]))
    res["chart"] = [
        {
            "idx": i + 1,
            "decode_tps": r["decode_tps"],
            "prefill_tps": r["prefill_tps"],
            "expert_hit_pct": r["expert_hit_pct"] or 0.0,
            "reuse_pct": r["reuse_pct"],
            "generated": r["generated"],
            "prompt_tokens": r["prompt_tokens"],
        }
        for i, r in enumerate(recent[-24:])
    ]

    if recent:
        dec_vals = [r["decode_tps"] for r in recent if r["generated"] >= 16]
        if not dec_vals:
            dec_vals = [r["decode_tps"] for r in recent]
        exp_vals = [r["expert_hit_pct"] for r in recent if r["expert_hit_pct"] is not None]
        kv_vals = [r["kv_hit_pct"] for r in recent if r["kv_hit_pct"] is not None]
        sfx_ok = sum(r["suffix_ok"] for r in recent)
        sfx_tot = sum(r["suffix_drafts"] for r in recent)
        reused_req = [r["reuse_pct"] for r in recent if r["reused_tokens"] > 0]
        pf_heavy = [r["prefill_tps"] for r in recent if r["read_tokens"] >= 512]
        res["summary"] = {
            "latest_decode_tps": recent[-1]["decode_tps"],
            "avg_decode_tps": round(sum(dec_vals) / len(dec_vals), 1) if dec_vals else 0.0,
            "peak_decode_tps": round(max(dec_vals), 1) if dec_vals else 0.0,
            "latest_prefill_tps": pf_heavy[-1] if pf_heavy else recent[-1]["prefill_tps"],
            "avg_expert_hit_pct": round(sum(exp_vals) / len(exp_vals), 1) if exp_vals else 0.0,
            "avg_draft_accept_pct": round(sum(r["draft_accept_pct"] for r in recent) / len(recent), 1),
            "avg_suffix_accept_pct": round(100.0 * sfx_ok / sfx_tot, 1) if sfx_tot > 0 else 0.0,
            "avg_kv_hit_pct": round(sum(kv_vals) / len(kv_vals), 2) if kv_vals else 100.0,
            "avg_reuse_pct": round(sum(reused_req) / len(reused_req), 1) if reused_req else 0.0,
            "total_generated": sum(r["generated"] for r in recent),
            "request_count": len(recent),
        }
    return res


def collect_metrics(svc: Any, log_path: str | None = None) -> dict[str, Any]:
    # Live engine status (busy/idle + current streaming tok/s) — never touches api_key or text
    live_status: dict[str, Any] = {"busy": False, "phase": "idle", "tokens": 0, "tokens_per_s": 0.0}
    try:
        with svc.status_lock:
            s = dict(svc.status)
        live_status["busy"] = bool(s.get("busy", False))
        live_status["phase"] = s.get("phase") or ("generating" if live_status["busy"] else "idle")
        live_status["tokens"] = int(s.get("tokens") or 0)
        if live_status["busy"] and s.get("first_token"):
            live_status["tokens_per_s"] = round(float(svc._tok_s()), 1)
            live_status["elapsed_s"] = round(time.time() - float(s.get("started", time.time())), 1)
    except Exception:
        pass

    # Avoid spawning nvidia-smi / dmesg during active generation (#905 kernel nv_lock PCIe BAR jitter)
    gpu_ttl = 20.0 if live_status["busy"] else 1.5
    dmesg_ttl = 60.0 if live_status["busy"] else 15.0
    gpus = _cached("gpus", gpu_ttl, _read_gpus)
    host = _cached("host", 2.0, _read_host)
    health = _cached("dmesg_health", dmesg_ttl, _read_dmesg_health)

    # Resolve log path from svc config if not explicitly passed
    if not log_path:
        cfg = getattr(svc, "config", None) or getattr(svc, "cfg", None)
        if isinstance(cfg, dict):
            log_path = cfg.get("log")
        if not log_path:
            eng = getattr(svc, "engine", None)
            lp = getattr(eng, "log_path", None) or getattr(eng, "log", None)
            if isinstance(lp, (str, Path)):
                log_path = str(lp)
    if not log_path:
        for cand in ("/root/Strata-0.1.34/strata-iq3_s.log", "strata-iq3_s.log"):
            if os.path.isfile(cand):
                log_path = cand
                break

    log_data = _cached(f"log:{log_path}", 1.5, lambda: _parse_engine_log(log_path))

    # Build a fresh v2_features snapshot overlaying live svc config & sysfs BAR1 fallback
    raw_v2 = log_data.get("v2_features") or _default_v2_features()
    v2_features: dict[str, Any] = {k: dict(v) for k, v in raw_v2.items()}
    v2_loop = v2_features["loop"]
    v2_p2p = v2_features["p2p"]
    try:
        if getattr(svc, "loop_direct_t1", False):
            v2_loop["direct_t1"] = True
        cfg = getattr(svc, "config", None) or getattr(svc, "cfg", None)
        if isinstance(cfg, dict):
            if cfg.get("loop_direct_t1") is True:
                v2_loop["direct_t1"] = True
            if cfg.get("loop_think_only") is True:
                v2_loop["think_only"] = True
            samp = cfg.get("sampling")
            if isinstance(samp, dict) and samp.get("loop_think_only") is True:
                v2_loop["think_only"] = True
        sd = getattr(svc, "sampling_defaults", None)
        if isinstance(sd, dict) and sd.get("loop_think_only") is True:
            v2_loop["think_only"] = True
        eng_info = getattr(getattr(svc, "engine", None), "info", None)
        if isinstance(eng_info, dict):
            if eng_info.get("loop_think_only") in (1, "1", True):
                v2_loop["think_only"] = True
            if not v2_loop["loaded"] and eng_info.get("loop_passes") is not None:
                lp = int(eng_info["loop_passes"])
                if lp >= 2:
                    v2_loop["loaded"] = True
                    v2_loop["passes"] = lp
                    if eng_info.get("loop_cd_omega") is not None:
                        v2_loop["cd_omega"] = round(float(eng_info["loop_cd_omega"]), 3)
                    if eng_info.get("loop_cd_thinking") in (1, "1", True):
                        v2_loop["cd_thinking"] = True
    except Exception:
        pass

    if v2_p2p.get("bar1_mib", 0) <= 0 and gpus:
        bar1_vals = [g["bar1_mib"] for g in gpus if g.get("bar1_mib", 0) > 0]
        if bar1_vals:
            v2_p2p["bar1_mib"] = min(bar1_vals)

    return {
        "ts": int(time.time()),
        "service": {
            "brand": "strata-ampere",
            "model": getattr(svc, "model", "unknown"),
            "max_context": svc.reported_ctx() if hasattr(svc, "reported_ctx") else 0,
            "loaded": bool(svc.loaded()) if hasattr(svc, "loaded") else True,
            "vision": getattr(svc, "vision", None) is not None,
            "live": live_status,
        },
        "gpus": gpus,
        "host": host,
        "health": health,
        "engine": log_data,
        "v2_features": v2_features,
    }
