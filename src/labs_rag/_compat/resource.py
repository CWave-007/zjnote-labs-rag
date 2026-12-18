"""资源守护（v1.14.0 P0）：任何"会吃 CPU/内存"的动作，先问一句"现在能不能跑"。

背景：用户机器 16 核 / 7.8 GB，服务 + dsh + Chrome 已占约 3 GB。历史事故有两类：
  ① 并行起多个 headless Chrome → CPU 打满、机器近乎死机（v1.13.0 已用 chrome_slot 串行解决）；
  ② 批量重抽/批量翻译把 WAL 与内存顶上去 → 系统开始换页。
本模块只做两件事：读 `/proc/loadavg` 与 `/proc/meminfo`，给出"等一会儿再干"的判定。
所有阈值都可用环境变量覆盖（ZJ_MAX_LOAD / ZJ_MIN_FREE_MB），默认值按本机实测基线设定。
"""
from __future__ import annotations

import os
import time


def load1() -> float:
    try:
        with open("/proc/loadavg", encoding="utf-8") as f:
            return float(f.read().split()[0])
    except Exception:
        return 0.0


def mem_available_mb() -> int:
    """可用内存（MB）：优先 MemAvailable，取不到就退 Free+Buffers。"""
    try:
        kv = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, _, rest = line.partition(":")
                kv[k.strip()] = int(rest.strip().split()[0])     # kB
        if "MemAvailable" in kv:
            return kv["MemAvailable"] // 1024
        return (kv.get("MemFree", 0) + kv.get("Buffers", 0) + kv.get("Cached", 0)) // 1024
    except Exception:
        return 99999


def max_load() -> float:
    return float(os.environ.get("ZJ_MAX_LOAD", "6"))


def min_free_mb() -> int:
    return int(os.environ.get("ZJ_MIN_FREE_MB", "1200"))


def snapshot() -> dict:
    return {"load1": round(load1(), 2), "mem_available_mb": mem_available_mb(),
            "max_load": max_load(), "min_free_mb": min_free_mb()}


def room() -> tuple[bool, str]:
    """现在能不能开工：返回 (ok, 说明)。"""
    l1, free = load1(), mem_available_mb()
    if l1 > max_load():
        return False, f"load1 {l1:.2f} > {max_load():.1f}"
    if free < min_free_mb():
        return False, f"可用内存 {free} MB < {min_free_mb()} MB"
    return True, f"load1 {l1:.2f} · 可用 {free} MB"


def wait_for_room(*, timeout_s: float = 300.0, poll_s: float = 10.0,
                  label: str = "") -> tuple[bool, str]:
    """等到有资源余量；超时返回 (False, 最后一次说明)。"""
    t0 = time.time()
    while True:
        ok, why = room()
        if ok:
            return True, why
        if time.time() - t0 >= timeout_s:
            return False, why
        print(f"[resource] {label or '等待'}: {why} → {poll_s:.0f}s 后重试", flush=True)
        time.sleep(poll_s)
