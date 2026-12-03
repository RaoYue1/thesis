# 独立审计：不调用解码器，重新核算调度约束、物理服务量和停传。
"""Independent, read-only audit of executed v12 schedules.

This module deliberately does not import the decoder or optimizer. It derives
interference, service, association and terminal-stop state from raw saved actions.
An audit therefore also detects corrupted exports and decoder regressions.
All time labels in diagnostics are zero-based Python slot indices.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .models import initial_state


# 从已执行动作独立重算约束和指标，检查导出是否自洽。
def audit_result(scene: Any, result: Any, max_violations: int = 100) -> dict:
    """Return JSON-compatible feasibility, physical-model and state checks.

    ``violations`` is bounded for large runs; ``violation_count`` is not.
    The audit never repairs the supplied trajectory. Every accepted handover,
    active receive beam and subcarrier assignment is checked independently.
    """
    cfg, tr = scene.cfg, result.traces
    T, S, C, U = cfg.slots, cfg.satellites, cfg.cells, cfg.users
    B, F, L = cfg.beams, cfg.subcarriers, cfg.ho_slots
    errors: list[str] = []
    count = 0
    checks: dict[str, Any] = {"slots": T, "resource_positions": T * S * B * F,
                              "accepted_handovers": 0,
                              "active_transmissions": 0,
                              "independent_of_decoder": True}

    # 记录违规总数；详细错误条数设上限，避免日志无限增长。
    def fail(message: str) -> None:
        nonlocal count
        count += 1
        if len(errors) < max(0, max_violations):
            errors.append(message)

    # 类别和布尔量严格比较，连续计算量允许小幅浮点误差。
    def same(name: str, actual: Any, expected: Any,
             rtol: float = 1e-8, atol: float = 1e-7) -> None:
        a, e = np.asarray(actual), np.asarray(expected)
        if a.shape != e.shape:
            fail(f"{name}: shape {a.shape} != {e.shape}")
            return
        if a.dtype.kind in "biu" and e.dtype.kind in "biu":
            wrong = a != e
        else:
            wrong = ~np.isclose(a, e, rtol=rtol, atol=atol)
        if np.any(wrong):
            idx = tuple(int(i) for i in np.argwhere(wrong)[0])
            fail(f"{name}{idx}: {a[idx]!r} != independently expected {e[idx]!r}")

    # 先检查数组形状和数值合法性，再逐隙检查物理量与状态。
    shapes = {
        "queue": (T + 1, U), "delivered": (T, U), "capacity": (T, U),
        "association": (T, C), "switching": (T, C), "start": (T, C),
        "completion": (T, C), "handover_completed": (T, C), "handover_failed": (T, C),
        "stop": (T, U), "served": (T, U), "beam_cells": (T, S, B),
        "users": (T, S, B, F), "power": (T, S, B, F),
        "sinr": (T, S, B, F), "interference": (T, S, B, F),
        "penalty": (T,), "solve_seconds": (T,),
    }
    for optional in ("target", "next_start_after"):
        if optional in tr:
            shapes[optional] = (T, C)
    if "repairs" in tr:
        shapes["repairs"] = (T,)
    for key, shape in shapes.items():
        if key not in tr:
            fail(f"missing trace: {key}")
            continue
        arr = np.asarray(tr[key])
        if arr.shape != shape:
            fail(f"{key}: shape {arr.shape} != {shape}")
        if arr.dtype.kind not in "biuf":
            fail(f"{key}: non-numeric trace dtype {arr.dtype}")
        elif not np.all(np.isfinite(arr)):
            fail(f"{key}: non-finite values")
    if count:
        return dict(passed=False, violations=errors, violation_count=count, checks=checks)
    for key in ("association", "start", "completion", "beam_cells", "users"):
        if np.any(np.asarray(tr[key]) != np.floor(tr[key])):
            fail(f"{key}: fractional categorical value")
    for key in ("switching", "handover_completed", "handover_failed", "stop", "served"):
        if not np.all(np.isin(tr[key], [0, 1])):
            fail(f"{key}: indicator outside {{0,1}}")
    if np.any(tr["queue"] < -1e-7) or np.any(tr["delivered"] < -1e-7):
        fail("negative queue or delivered bits")
    if np.any(tr["power"] < 0) or np.any(tr["power"] > cfg.power_max_w + 1e-12):
        fail("C9: transmit power outside [0,Pmax]")
    if np.any(tr["solve_seconds"] < 0):
        fail("negative solve time")

    # Initial access is pre-established, as specified in the experiment plan.
    # Its deterministic load balancing is isolated from the chronological kernel.
    initial = initial_state(scene)
    assoc, target, finish, next_start = (initial.association.copy(), initial.target.copy(),
                                        initial.finish.copy(), initial.next_start_after.copy())
    same("initial queue", tr["queue"][0], np.full(U, cfg.initial_queue_bits))
    noise = 1.380649e-23 * 10.0 ** ((cfg.rx_gain_dbi - cfg.gt_dbk) / 10.0) * cfg.subcarrier_bw_hz
    users_by_cell = [np.flatnonzero(scene.cell_of == c) for c in range(C)]
    recomputed_penalty = np.zeros(T)
    recomputed_stop = np.zeros((T, U), dtype=bool)
    weights = np.array(cfg.terminal_weights if cfg.terminal_weights is not None else [1.0] * U)

    # 从已保存的启动动作独立递推关联，不能直接相信导出的关联结果。
    for t in range(T):
        q = np.asarray(tr["queue"][t])
        starts = np.asarray(tr["start"][t], dtype=int)
        completed = np.zeros(C, bool)
        failed = np.zeros(C, bool)
        for c in range(C):
            if target[c] >= 0 and finish[c] <= t:
                completed[c] = scene.available[t, target[c], c]
                failed[c] = not completed[c]
                assoc[c] = target[c] if scene.available[t, target[c], c] else -1
                target[c], finish[c] = -1, -1
            if assoc[c] >= 0 and not scene.available[t, assoc[c], c]:
                assoc[c] = -1
            s = starts[c]
            if s == -1:
                continue
            checks["accepted_handovers"] += 1
            location = f"t={t},cell={c}"
            valid = 0 <= s < S
            if not valid:
                fail(f"handover target outside satellite set at {location}: {s}")
            if target[c] >= 0:
                fail(f"C2b: overlapping handover at {location}")
                valid = False
            if t < next_start[c]:
                fail(f"C2b: restart before fixed waiting time elapsed at {location}")
                valid = False
            if not np.any(q[users_by_cell[c]] > 0):
                fail(f"C2a: handover without backlog at {location}")
                valid = False
            if s == assoc[c]:
                fail(f"same-target handover at {location}")
                valid = False
            if t + L >= T:
                fail(f"handover has no business slot inside horizon at {location}")
                valid = False
            elif 0 <= s < S:
                if not np.all(scene.available[t:t + L + 1, s, c]):
                    fail(f"C2a: target lacks full build/first-business coverage at {location}")
                    valid = False
                if not scene.eligible[t, s, c]:
                    fail(f"C2a: target is ineligible at {location}")
                    valid = False
            if valid:
                assoc[c], target[c] = -1, s
                finish[c], next_start[c] = t + L, t + L
        switching = (target >= 0) & (t < finish)
        same(f"handover completion[t={t}]", tr["handover_completed"][t], completed)
        same(f"handover failure[t={t}]", tr["handover_failed"][t], failed)
        same(f"association[t={t}]", tr["association"][t], assoc)
        same(f"switching[t={t}]", tr["switching"][t], switching)
        same(f"completion[t={t}]", tr["completion"][t], finish)
        if "target" in tr:
            same(f"target[t={t}]", tr["target"][t], target)
        if "next_start_after" in tr:
            same(f"next_start_after[t={t}]", tr["next_start_after"][t], next_start)

        beam = np.asarray(tr["beam_cells"][t], dtype=int)
        alloc = np.asarray(tr["users"][t], dtype=int)
        powers = np.asarray(tr["power"][t])
        beam_on = np.zeros(C, dtype=bool)
        seen_users: set[int] = set()
        active: list[tuple[int, int, int, int, int, float]] = []
        for s in range(S):
            for b in range(B):
                c = beam[s, b]
                if c < -1 or c >= C:
                    fail(f"beam target outside cell set at t={t},sat={s},beam={b}")
                    continue
                if c >= 0:
                    if beam_on[c]:
                        fail(f"C3: cell on multiple beams at t={t},cell={c}")
                    beam_on[c] = True
                    if assoc[c] != s or switching[c] or not scene.available[t, s, c]:
                        fail(f"C5: beam points to unlinked/uncovered cell at t={t},sat={s},cell={c}")
                for f in range(F):
                    u, p = alloc[s, b, f], float(powers[s, b, f])
                    location = f"t={t},sat={s},beam={b},subcarrier={f}"
                    if u == -1:
                        if p != 0:
                            fail(f"C9: idle resource has nonzero power at {location}")
                        continue
                    if u < 0 or u >= U:
                        fail(f"user outside terminal set at {location}: {u}")
                        continue
                    if p <= 0:
                        fail(f"allocated terminal has nonpositive power at {location}")
                    if u in seen_users:
                        fail(f"C8: duplicate terminal allocation at {location},user={u}")
                    seen_users.add(u)
                    if c < 0:
                        fail(f"C6: transmission on idle beam at {location}")
                        continue
                    if scene.cell_of[u] != c:
                        fail(f"C6: user/cell mismatch at {location},user={u},cell={c}")
                    if not scene.cover[t, s, u]:
                        fail(f"C6: terminal lacks complete-slot coverage at {location},user={u}")
                    if q[u] <= 0:
                        fail(f"padding counted as transmission at {location},user={u}")
                    active.append((s, b, f, c, u, p))
        checks["active_transmissions"] += len(active)

        expected_capacity = np.zeros(U)
        expected_sinr = np.zeros((S, B, F))
        expected_interference = np.zeros((S, B, F))
        for s, b, f, c, u, p in active:
            # Every other transmitter on f is received through THIS beam's
            # pointing, regardless of the other transmitter's serving satellite.
            inter = math.fsum(pp * float(scene.gains[t, s, c, v])
                             for _, _, ff, _, v, pp in active if ff == f and v != u)
            gamma = p * float(scene.gains[t, s, c, u]) / (noise + inter)
            expected_interference[s, b, f] = inter
            expected_sinr[s, b, f] = gamma
            expected_capacity[u] += cfg.dt * cfg.subcarrier_bw_hz * math.log1p(gamma) / math.log(2.0)
        same(f"interference[t={t}]", tr["interference"][t], expected_interference,
             rtol=1e-8, atol=max(noise * 1e-8, 1e-35))
        same(f"SINR[t={t}]", tr["sinr"][t], expected_sinr, atol=1e-10)
        same(f"Shannon capacity[t={t}]", tr["capacity"][t], expected_capacity)
        # 容量与隙初队列取较小值，然后核对数据守恒。
        expected_delivered = np.minimum(q, expected_capacity)
        same(f"effective data[t={t}]", tr["delivered"][t], expected_delivered)
        expected_queue = q - expected_delivered + scene.arrivals[t]
        same(f"queue conservation[t={t}]", tr["queue"][t + 1], expected_queue)

        served = expected_delivered > 0
        # 停传使用严格零传输判定；浮点误差容差只用于连续物理量比较。
        stop = (q > 0) & (expected_delivered == 0)
        recomputed_stop[t] = stop
        penalty = cfg.dt * cfg.lambda0_bps * cfg.rho ** t * float(np.dot(weights, stop))
        recomputed_penalty[t] = penalty
        same(f"served[t={t}]", tr["served"][t], served)
        same(f"terminal stop[t={t}]", tr["stop"][t], stop)
        same(f"absolute-time penalty[t={t}]", tr["penalty"][t], penalty)

    total_data = float(np.asarray(tr["delivered"]).sum())
    total_penalty = float(recomputed_penalty.sum())
    total_stop = float(recomputed_stop.sum() * cfg.dt)
    expected_summary = {
        "throughput_bits": total_data,
        "objective_bits": total_data - total_penalty,
        "total_penalty_bits": total_penalty,
        "total_stop_s": total_stop,
        "mean_stop_s": total_stop / U,
        "handover_completed_count": int(tr["handover_completed"].sum()),
        "handover_failed_count": int(tr["handover_failed"].sum()),
        "handover_count": int(checks["accepted_handovers"]),
        "mean_queue_bits": float(np.asarray(tr["queue"])[1:].mean()),
        "final_queue_bits": float(np.asarray(tr["queue"])[-1].sum()),
        "never_served_users": int((~np.asarray(tr["served"]).any(axis=0)).sum()),
        "noise_w_per_subcarrier": noise,
    }
    # 停传比例以有积压的终端时隙为分母；没有业务时该比例为空。
    busy = int((np.asarray(tr["queue"][:-1]) > 0).sum())
    expected_ratio = float(recomputed_stop.sum() / busy) if busy else None
    if result.summary.get("stop_ratio") != expected_ratio:
        fail("summary.stop_ratio: does not match terminal-stop/busy-terminal slots")
    for name, expected in expected_summary.items():
        if name in result.summary:
            same(f"summary.{name}", result.summary[name], expected,
                 atol=max(noise * 1e-8, 1e-35) if name == "noise_w_per_subcarrier" else 1e-7)
    checks["independently_recomputed_summary"] = expected_summary
    checks["queue_balance_residual_bits"] = float(
        np.asarray(tr["queue"])[0].sum() + np.asarray(scene.arrivals).sum()
        - total_data - np.asarray(tr["queue"])[-1].sum())
    return dict(passed=count == 0, violations=errors, violation_count=count, checks=checks)


# Short alias used by external experiment scripts.
audit = audit_result


# 穷举有限的小规模离散方案，给搜索结果提供独立参照。
