#!/usr/bin/env python3
"""
Fixed 3-Scenario Benchmark Harness for Strata Dual RTX 3080 20G (TP=2 + EP=2).

Scenarios:
  1. short_4k   : ~4K input tokens  -> 256 output tokens (cold prefill TTFT + short-ctx decode)
  2. long_32k   : ~32K input tokens -> 256 output tokens (long-ctx TTFT, QSA/GDN & PCIe AR stress)
  3. multi_turn : 6 consecutive turns accumulating history (prefix reuse, adaptive expert warming, VRAM stability)

Metrics captured per run:
  - Client streaming TTFT (ms) & Engine exact TTFT / prompt_ms
  - Prefill tok/s & Decode tok/s (wall + engine predicted_per_second)
  - Draft acceptance %
  - TRUE Dual-GPU Combined Hot-Expert Hit Rate (%), GPU0 share (%), GPU1 share (%), CPU Cold-Miss (%)
    (Corrects Strata's TP=2 telemetry quirk where raw `hit_rate` = GPU0/(GPU0+CPU) and `pcie_share` includes GPU1 hits)
  - Per-GPU VRAM used / free / total (MiB), peak VRAM, GPU temp/power, Xid/AER/OOM health
  - Output SHA256 digest for lossless regression verification

Usage:
  export STRATA_API_KEY="your_api_key"
  python3 tools/bench_3080_tp2.py --url http://127.0.0.1:8080 --out bench_baseline.json
  python3 tools/bench_3080_tp2.py --url http://127.0.0.1:8080 --out bench_opt.json --compare bench_baseline.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Deterministic Prompt Builders (calibrated for Qwen3.8 tokenizer ~3.6-4.0 chars/tok for mixed ASCII/code)
# ---------------------------------------------------------------------------

_TECH_BLOCK = (
    "Module {idx:04d} — Distributed Heterogeneous MoE Inference Design Notes:\n"
    "In a dual-GPU Tensor-Parallel (TP=2) + Disjoint Expert-Parallel (EP=2) architecture over PCIe Gen4 "
    "without NVLink, dense attention projections (GDN linear recurrence and QSA sparse attention) shard "
    "50/50 across GPU0 and GPU1, requiring two BF16 AllReduce barriers per transformer layer. Routed MoE "
    "experts (512 experts per layer, top-10 routing, intermediate width 640) are partitioned disjointly "
    "between GPU0 and GPU1 VRAM caches while uncached cold experts execute on the host CPU AVX2 pool "
    "bound by DDR4 memory bandwidth. Checkpoint marker: SEC_{idx:04d}_HASH_{chk}.\n\n"
)


def _make_filler_corpus(target_tokens: int, seed_tag: str, needle_key: str, needle_val: str) -> str:
    """Build a deterministic ~target_tokens prompt with an embedded needle at ~65% depth."""
    # Empirically ~136 tokens (~620 ASCII chars) per _TECH_BLOCK on Qwen3.8 BPE tokenizer.
    n_blocks = max(4, int(round(target_tokens / 136.0)))
    needle_pos = int(n_blocks * 0.65)
    parts: List[str] = [
        f"[BENCH_RUN_NONCE={seed_tag}]\n"
        "You are an expert CUDA/C++ systems architect reviewing a large technical design corpus.\n"
        "Read all modules carefully and follow the final instruction precisely.\n\n"
    ]
    for i in range(n_blocks):
        chk = hashlib.md5(f"{seed_tag}:{i}".encode()).hexdigest()[:6].upper()
        parts.append(_TECH_BLOCK.format(idx=i, chk=chk))
        if i == needle_pos:
            parts.append(
                f"CRITICAL AUDIT RECORD (Module {i:04d}): "
                f"The verified calibration code for {needle_key} is {needle_val}. "
                f"Remember this exact string verbatim.\n\n"
            )
    return "".join(parts)


def build_short_4k_messages(nonce: str) -> Tuple[List[Dict[str, str]], str]:
    needle = "K86_ALPHA_4096"
    corpus = _make_filler_corpus(target_tokens=3950, seed_tag=f"short4k-{nonce}", needle_key="SHORT4K", needle_val=needle)
    prompt = (
        corpus
        + "Task:\n"
        + "1. State the exact calibration code for SHORT4K.\n"
        + "2. Explain in 3 concise technical paragraphs how disjoint EP=2 hot-expert caching interacts with "
        + "DDR4 CPU cold-expert stalls and PCIe AllReduce barriers on dual RTX 3080 20G GPUs.\n"
    )
    return [{"role": "user", "content": prompt}], needle


def build_long_32k_messages(nonce: str) -> Tuple[List[Dict[str, str]], str]:
    needle = "K86_OMEGA_32768"
    corpus = _make_filler_corpus(target_tokens=32500, seed_tag=f"long32k-{nonce}", needle_key="LONG32K", needle_val=needle)
    prompt = (
        corpus
        + "Task:\n"
        + "1. State the exact calibration code for LONG32K.\n"
        + "2. Summarize the three primary hardware bottlenecks at 32K prefill and decode on dual RTX 3080 20G "
        + "(PCIe BAR1 P2P bandwidth, QSA indexer sync, and CPU cold-expert DDR4 wall) in structured bullet points.\n"
    )
    return [{"role": "user", "content": prompt}], needle


MULTI_TURN_FOLLOWUPS = [
    "Turn 2: Propose a concrete async prefetch schedule that overlaps layer L+1 CPU cold-expert execution with layer L attention on GPU0/GPU1. Give pseudocode.",
    "Turn 3: Now analyze what happens to PCIe Gen4 bus contention if both GPU0 and GPU1 stream cold experts over PCIe simultaneously while also running BF16 P2P AllReduce.",
    "Turn 4: Compare whole-expert disjoint EP=2 against hybrid TP+EP (replicating or slicing only the top-16 hottest experts per layer). Quantify VRAM cost vs skew reduction.",
    "Turn 5: Write a compact C++ helper that computes true dual-GPU hit rate, per-layer GPU0/GPU1 imbalance ratio, and DDR4 cold-expert bytes/window from ExpertDispatch counters.",
    "Turn 6: Finally, recall the exact calibration code from the initial context (MULTITURN) and list the top 3 profiling metrics we must verify in Nsight Systems before changing any code.",
]


# ---------------------------------------------------------------------------
# HTTP Helpers (stdlib only)
# ---------------------------------------------------------------------------

def http_get_json(url: str, api_key: Optional[str] = None, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def sample_gpu_state(base_url: str) -> Dict[str, Any]:
    """Fetch per-GPU VRAM, temp, power, util, and Xid health from /api/ampere/metrics."""
    data = http_get_json(f"{base_url}/api/ampere/metrics", timeout=10.0)
    if not data:
        return {"gpus": [], "health": {}, "v2_features": {}}
    gpus = []
    for g in data.get("gpus", []):
        gpus.append({
            "index": g.get("index"),
            "vram_used_mib": g.get("vram_used_mib"),
            "vram_free_mib": g.get("vram_free_mib"),
            "vram_total_mib": g.get("vram_total_mib"),
            "util_pct": g.get("util_pct"),
            "temp_c": g.get("temp_c"),
            "power_w": g.get("power_w"),
            "bar1_mib": g.get("bar1_mib"),
        })
    return {
        "gpus": gpus,
        "health": data.get("health", {}),
        "v2_features": data.get("v2_features", {}),
        "latest_engine_req": (data.get("engine", {}).get("requests") or [None])[0],
    }


def fetch_server_metrics_tail(base_url: str, api_key: Optional[str]) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Read /metrics (in-memory DONE records, newest-first) to get exact hit_rate, pcie_share, first_engine_token_s."""
    data = http_get_json(f"{base_url}/metrics", api_key=api_key, timeout=10.0)
    if not data or not isinstance(data.get("requests"), list):
        return -1, None
    reqs = data["requests"]
    total_cnt = int((data.get("totals") or {}).get("requests", len(reqs)))
    return total_cnt, (reqs[0] if reqs else None)


def compute_tp2_hit_breakdown(
    raw_gpu0_hit_ratio: Optional[float],
    raw_offload_share: Optional[float],
) -> Dict[str, Optional[float]]:
    """
    Reconstruct TRUE dual-GPU VRAM hit rate from Strata's TP=2 DONE counters.

    In generate.cpp (TP=2, --pcie-frac 0, STRATA_TP2_GPU1_MISS_256=0):
      - raw_gpu0_hit_ratio = hits / lookups           = GPU0_hits / (GPU0_hits + CPU_misses)
      - raw_offload_share  = offloaded / (lookups + offloaded) = GPU1_hits / Total_routed

    Therefore:
      - gpu1_share         = raw_offload_share
      - gpu0_share         = raw_gpu0_hit_ratio * (1 - raw_offload_share)
      - combined_vram_hit  = gpu0_share + gpu1_share
      - cpu_cold_miss      = 1 - combined_vram_hit
    """
    if raw_gpu0_hit_ratio is None:
        return {
            "raw_gpu0_hit_pct": None,
            "gpu0_share_pct": None,
            "gpu1_share_pct": None,
            "combined_vram_hit_pct": None,
            "cpu_cold_miss_pct": None,
        }
    g0_r = float(raw_gpu0_hit_ratio)
    if g0_r > 1.0:
        g0_r /= 100.0
    off_r = float(raw_offload_share) if raw_offload_share is not None else 0.0
    if off_r > 1.0:
        off_r /= 100.0
    gpu1_share = off_r
    gpu0_share = g0_r * (1.0 - off_r)
    combined = min(1.0, max(0.0, gpu0_share + gpu1_share))
    cpu_miss = max(0.0, 1.0 - combined)
    return {
        "raw_gpu0_hit_pct": round(g0_r * 100.0, 2),
        "gpu0_share_pct": round(gpu0_share * 100.0, 2),
        "gpu1_share_pct": round(gpu1_share * 100.0, 2),
        "combined_vram_hit_pct": round(combined * 100.0, 2),
        "cpu_cold_miss_pct": round(cpu_miss * 100.0, 2),
    }


def run_chat_stream(
    base_url: str,
    api_key: Optional[str],
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    enable_thinking: bool,
    loop_passes: Optional[int],
    save_checkpoint: bool,
    timeout: float,
) -> Dict[str, Any]:
    """Execute one streaming /v1/chat/completions call and gather full timing + expert + VRAM telemetry."""
    pre_gpu = sample_gpu_state(base_url)
    pre_req_count, _ = fetch_server_metrics_tail(base_url, api_key)

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "strata_checkpoint": save_checkpoint,
    }
    if loop_passes is not None:
        payload["loop_passes"] = loop_passes

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    timings: Dict[str, Any] = {}
    usage: Dict[str, Any] = {}
    finish_reason: Optional[str] = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "timings" in obj and isinstance(obj["timings"], dict):
                timings = obj["timings"]
            if "usage" in obj and isinstance(obj["usage"], dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                if (r_txt or c_txt) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if r_txt:
                    reasoning_chunks.append(r_txt)
                if c_txt:
                    content_chunks.append(c_txt)

    t_end = time.perf_counter()

    # Wait briefly so /metrics and /api/ampere/metrics flush DONE record
    post_req: Optional[Dict[str, Any]] = None
    for _ in range(10):
        cnt, tail = fetch_server_metrics_tail(base_url, api_key)
        if cnt > pre_req_count and tail is not None:
            post_req = tail
            break
        time.sleep(0.15)
    post_gpu = sample_gpu_state(base_url)

    full_content = "".join(content_chunks)
    full_reasoning = "".join(reasoning_chunks)
    full_text = (f"<think>{full_reasoning}</think>\n" if full_reasoning else "") + full_content
    out_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]

    wall_total_ms = (t_end - t0) * 1000.0
    client_ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else wall_total_ms

    # Reconcile engine metrics from /metrics DONE record, inline timings, or /api/ampere/metrics
    eng_prompt_ms = (
        timings.get("prompt_ms")
        or (post_req.get("prompt_ms") if post_req else None)
    )
    eng_first_tok_ms = (
        round(float(post_req["first_engine_token_s"]) * 1000.0, 2)
        if post_req and post_req.get("first_engine_token_s") is not None
        else eng_prompt_ms
    )
    prompt_tokens = (
        timings.get("prompt_n")
        or (post_req.get("prompt_tokens") if post_req else None)
        or usage.get("prompt_tokens")
    )
    reused_tokens = (
        timings.get("cache_n")
        if timings.get("cache_n") is not None
        else (post_req.get("reused") if post_req else 0)
    )
    read_tokens = (
        (post_req.get("prompt_read") if post_req else None)
        or (max(0, int(prompt_tokens) - int(reused_tokens or 0)) if prompt_tokens is not None else None)
    )
    predicted_n = (
        timings.get("predicted_n")
        or (post_req.get("engine_generated") if post_req else None)
        or usage.get("completion_tokens")
        or 0
    )
    decode_ms = (
        timings.get("predicted_ms")
        or (post_req.get("decode_ms") if post_req else None)
    )
    decode_tps = (
        timings.get("predicted_per_second")
        or (post_req.get("decode_tok_s") if post_req else None)
    )
    if decode_tps is None and decode_ms and decode_ms > 0 and predicted_n:
        decode_tps = predicted_n / (decode_ms / 1000.0)

    prefill_tps = timings.get("prompt_per_second")
    if prefill_tps is None and eng_prompt_ms and eng_prompt_ms > 0 and read_tokens:
        prefill_tps = read_tokens / (eng_prompt_ms / 1000.0)

    draft_acc = timings.get("draft_n_accepted")
    draft_off = timings.get("draft_n")
    if draft_off is None and post_req:
        draft_acc = post_req.get("drafts_accepted")
        draft_off = post_req.get("drafts_offered")
    draft_accept_pct = (round(100.0 * draft_acc / draft_off, 2) if draft_off else None)

    raw_hit = post_req.get("hit_rate") if post_req else None
    raw_pcie = post_req.get("pcie_share") if post_req else None
    if raw_hit is None and post_gpu.get("latest_engine_req"):
        er = post_gpu["latest_engine_req"]
        raw_hit = er.get("expert_hit_pct")
        raw_pcie = er.get("pcie_offload_pct")

    hit_info = compute_tp2_hit_breakdown(raw_hit, raw_pcie)

    return {
        "prompt_tokens": prompt_tokens,
        "reused_tokens": reused_tokens,
        "read_tokens": read_tokens,
        "generated_tokens": predicted_n,
        "finish_reason": finish_reason,
        "client_ttft_ms": round(client_ttft_ms, 2),
        "engine_ttft_ms": round(float(eng_first_tok_ms), 2) if eng_first_tok_ms is not None else None,
        "prompt_ms": round(float(eng_prompt_ms), 2) if eng_prompt_ms is not None else None,
        "prefill_tps": round(float(prefill_tps), 2) if prefill_tps is not None else None,
        "decode_ms": round(float(decode_ms), 2) if decode_ms is not None else None,
        "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
        "wall_total_ms": round(wall_total_ms, 2),
        "draft_accept_pct": draft_accept_pct,
        "expert_cache": hit_info,
        "vram_before_mib": [g.get("vram_used_mib") for g in pre_gpu.get("gpus", [])],
        "vram_after_mib": [g.get("vram_used_mib") for g in post_gpu.get("gpus", [])],
        "vram_free_after_mib": [g.get("vram_free_mib") for g in post_gpu.get("gpus", [])],
        "gpu_temp_after_c": [g.get("temp_c") for g in post_gpu.get("gpus", [])],
        "health": post_gpu.get("health", {}),
        "output_sha256": out_sha256,
        "content_text": full_content,
        "full_text": full_text,
    }


# ---------------------------------------------------------------------------
# Scenario Runners
# ---------------------------------------------------------------------------

def run_scenario_single(
    name: str,
    messages: List[Dict[str, str]],
    expected_needle: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    res = run_chat_stream(
        base_url=args.url,
        api_key=args.api_key,
        model=args.model,
        messages=messages,
        max_tokens=args.max_tokens,
        enable_thinking=args.thinking,
        loop_passes=args.loop_passes,
        save_checkpoint=False,
        timeout=args.timeout,
    )
    needle_ok = expected_needle in res["full_text"]
    res.pop("content_text", None)
    res.pop("full_text", None)
    res["scenario"] = name
    res["needle_ok"] = needle_ok
    return res


def run_scenario_multiturn(nonce: str, args: argparse.Namespace) -> Dict[str, Any]:
    needle = "K86_MULTI_6TURNS"
    corpus = _make_filler_corpus(target_tokens=3000, seed_tag=f"mt-{nonce}", needle_key="MULTITURN", needle_val=needle)
    turn1_prompt = (
        corpus
        + "Turn 1: Briefly acknowledge the architecture notes and list the 4 components that are sharded 50/50 "
        + "across GPU0 and GPU1 vs the routed MoE experts."
    )
    messages: List[Dict[str, str]] = [{"role": "user", "content": turn1_prompt}]
    turns: List[Dict[str, Any]] = []

    for idx in range(len(MULTI_TURN_FOLLOWUPS) + 1):
        if idx > 0:
            messages.append({"role": "user", "content": MULTI_TURN_FOLLOWUPS[idx - 1]})
        t_res = run_chat_stream(
            base_url=args.url,
            api_key=args.api_key,
            model=args.model,
            messages=messages,
            max_tokens=min(args.max_tokens, 224),
            enable_thinking=args.thinking,
            loop_passes=args.loop_passes,
            save_checkpoint=True,  # Keep KV/GDN conversation prefix warm across turns
            timeout=args.timeout,
        )
        assistant_reply = t_res.pop("content_text", "")
        full_reply = t_res.pop("full_text", "")
        messages.append({"role": "assistant", "content": assistant_reply})
        t_res["turn"] = idx + 1
        if idx == len(MULTI_TURN_FOLLOWUPS):
            t_res["needle_ok"] = needle in full_reply
        turns.append(t_res)

    ttfts = [t["client_ttft_ms"] for t in turns if t.get("client_ttft_ms") is not None]
    dec_tpss = [t["decode_tps"] for t in turns if t.get("decode_tps") is not None]
    hits = [
        t["expert_cache"]["combined_vram_hit_pct"]
        for t in turns
        if t["expert_cache"].get("combined_vram_hit_pct") is not None
    ]
    vram_peaks = [
        max((t["vram_after_mib"][gi] for t in turns if len(t["vram_after_mib"]) > gi and t["vram_after_mib"][gi] is not None), default=None)
        for gi in range(2)
    ]
    vram_min_free = [
        min((t["vram_free_after_mib"][gi] for t in turns if len(t["vram_free_after_mib"]) > gi and t["vram_free_after_mib"][gi] is not None), default=None)
        for gi in range(2)
    ]

    return {
        "scenario": "multi_turn",
        "turns_count": len(turns),
        "turn1_ttft_ms": turns[0]["client_ttft_ms"],
        "followup_avg_ttft_ms": round(statistics.mean(ttfts[1:]), 2) if len(ttfts) > 1 else None,
        "avg_decode_tps": round(statistics.mean(dec_tpss), 2) if dec_tpss else None,
        "min_decode_tps": round(min(dec_tpss), 2) if dec_tpss else None,
        "max_decode_tps": round(max(dec_tpss), 2) if dec_tpss else None,
        "avg_combined_vram_hit_pct": round(statistics.mean(hits), 2) if hits else None,
        "hit_curve_pct": hits,
        "peak_vram_used_mib": vram_peaks,
        "min_vram_free_mib": vram_min_free,
        "needle_ok": turns[-1].get("needle_ok"),
        "turns": turns,
    }


# ---------------------------------------------------------------------------
# Pretty Reporting & Baseline Comparison
# ---------------------------------------------------------------------------

def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.2f}{suffix}"
    return f"{v}{suffix}"


def _delta_str(cur: Optional[float], base: Optional[float], higher_is_better: bool = True, pp: bool = False) -> str:
    if cur is None or base is None or (not pp and base == 0):
        return "-"
    diff = cur - base
    if pp:
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.2f}pp"
    pct = (diff / base) * 100.0
    sign = "+" if pct >= 0 else ""
    good = (diff > 0) if higher_is_better else (diff < 0)
    mark = " [UP]" if good and abs(pct) >= 1.0 else (" [DOWN]" if (not good) and abs(pct) >= 1.0 else " [=]")
    return f"{sign}{pct:.1f}%{mark}"


def print_summary(report: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> None:
    print("\n" + "=" * 96)
    print(f"Strata Dual RTX 3080 20G Benchmark Report | {report['timestamp']} | thinking={report['config']['thinking']} loop_passes={report['config']['loop_passes']}")
    print("=" * 96)
    header = f"{'Scenario':<12} {'InTok':>6} {'TTFT(ms)':>10} {'Prefill':>10} {'Decode':>10} {'VRAMHit%':>9} {'G0/G1/CPU%':>17} {'VRAM(MiB)':>13} {'Needle':>6}"
    print(header)
    print("-" * 96)

    for sc_name, sc in report["scenarios"].items():
        if sc_name == "multi_turn":
            ttft = sc.get("followup_avg_ttft_ms")
            dec = sc.get("avg_decode_tps")
            hit = sc.get("avg_combined_vram_hit_pct")
            vram = sc.get("peak_vram_used_mib") or []
            vram_s = "/".join(str(x) for x in vram) if vram else "N/A"
            in_tok = sc["turns"][-1].get("prompt_tokens") if sc.get("turns") else None
            g_split = f"curve:{len(sc.get('hit_curve_pct', []))}t"
            print(
                f"{sc_name:<12} {_fmt(in_tok):>6} {_fmt(ttft):>10} {'(reuse)':>10} "
                f"{_fmt(dec, ' t/s'):>10} {_fmt(hit, '%'):>9} {g_split:>17} {vram_s:>13} {str(sc.get('needle_ok')):>6}"
            )
        else:
            ec = sc.get("expert_cache", {})
            g_split = f"{_fmt(ec.get('gpu0_share_pct'))}/{_fmt(ec.get('gpu1_share_pct'))}/{_fmt(ec.get('cpu_cold_miss_pct'))}"
            vram = sc.get("vram_after_mib") or []
            vram_s = "/".join(str(x) for x in vram) if vram else "N/A"
            print(
                f"{sc_name:<12} {_fmt(sc.get('prompt_tokens')):>6} {_fmt(sc.get('client_ttft_ms')):>10} "
                f"{_fmt(sc.get('prefill_tps'), ' t/s'):>10} {_fmt(sc.get('decode_tps'), ' t/s'):>10} "
                f"{_fmt(ec.get('combined_vram_hit_pct'), '%'):>9} {g_split:>17} {vram_s:>13} {str(sc.get('needle_ok')):>6}"
            )

    if baseline:
        print("\n--- Comparison vs Baseline ---")
        for sc_name, sc in report["scenarios"].items():
            b_sc = baseline.get("scenarios", {}).get(sc_name)
            if not b_sc:
                continue
            if sc_name == "multi_turn":
                d_ttft = _delta_str(sc.get("followup_avg_ttft_ms"), b_sc.get("followup_avg_ttft_ms"), higher_is_better=False)
                d_dec = _delta_str(sc.get("avg_decode_tps"), b_sc.get("avg_decode_tps"), higher_is_better=True)
                d_hit = _delta_str(sc.get("avg_combined_vram_hit_pct"), b_sc.get("avg_combined_vram_hit_pct"), pp=True)
                print(f"  {sc_name:<12}: Followup-TTFT {d_ttft} | Avg-Decode {d_dec} | Combined-Hit {d_hit}")
            else:
                d_ttft = _delta_str(sc.get("client_ttft_ms"), b_sc.get("client_ttft_ms"), higher_is_better=False)
                d_dec = _delta_str(sc.get("decode_tps"), b_sc.get("decode_tps"), higher_is_better=True)
                d_hit = _delta_str(
                    sc.get("expert_cache", {}).get("combined_vram_hit_pct"),
                    b_sc.get("expert_cache", {}).get("combined_vram_hit_pct"),
                    pp=True,
                )
                sha_eq = "MATCH" if sc.get("output_sha256") == b_sc.get("output_sha256") else "DIFF!"
                print(f"  {sc_name:<12}: TTFT {d_ttft} | Decode {d_dec} | Combined-Hit {d_hit} | SHA256={sha_eq}")
    print("=" * 96 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fixed 3-Scenario Benchmark for Strata Dual RTX 3080 20G (TP=2)")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Strata server base URL")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""), help="Bearer API key (or env STRATA_API_KEY)")
    ap.add_argument("--model", default="qwen3.8-flash-next-unsloth-ud-q4_k_xl", help="Model name")
    ap.add_argument("--scenarios", default="short_4k,long_32k,multi_turn", help="Comma-separated: short_4k,long_32k,multi_turn")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max output tokens for single-turn scenarios")
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: False = direct T=1)")
    ap.add_argument("--loop-passes", type=int, default=None, help="Explicit loop_passes override (1 or 2)")
    ap.add_argument("--fixed-nonce", default="", help="Use fixed nonce instead of timestamp (allows prefix cache reuse across runs)")
    ap.add_argument("--timeout", type=float, default=600.0, help="HTTP read timeout in seconds")
    ap.add_argument("--out", default="", help="Write JSON report to this path")
    ap.add_argument("--compare", default="", help="Compare against a baseline JSON report")
    args = ap.parse_args()

    args.url = args.url.rstrip("/")
    nonce = args.fixed_nonce or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    selected = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    snap0 = sample_gpu_state(args.url)
    report: Dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "nonce": nonce,
        "config": {
            "url": args.url,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "thinking": args.thinking,
            "loop_passes": args.loop_passes,
            "v2_features": snap0.get("v2_features", {}),
        },
        "initial_gpus": snap0.get("gpus", []),
        "scenarios": {},
    }

    for sc in selected:
        print(f"[bench] Running scenario: {sc} ...", flush=True)
        if sc == "short_4k":
            msgs, needle = build_short_4k_messages(nonce)
            report["scenarios"][sc] = run_scenario_single(sc, msgs, needle, args)
        elif sc == "long_32k":
            msgs, needle = build_long_32k_messages(nonce)
            report["scenarios"][sc] = run_scenario_single(sc, msgs, needle, args)
        elif sc == "multi_turn":
            report["scenarios"][sc] = run_scenario_multiturn(nonce, args)
        else:
            print(f"[bench] Unknown scenario: {sc}", file=sys.stderr)
            return 2

    baseline = None
    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    print_summary(report, baseline)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[bench] Saved JSON report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
