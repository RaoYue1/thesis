# 核心计算：修复一个时隙的指令，计算传输量、停传惩罚并更新状态。
"""Numba chronological decoder implementing the v12 terminal-stop model.

Zero-based Python t corresponds to patent slot t+1. State is mutated only inside
the supplied copy; candidate evaluations never modify the executed state.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit


# 按时间顺序处理状态与资源；非法指令修复为空闲。
@njit(cache=True)
def step_core(t, queue, assoc, target, finish, next_start,
              h_gene, beam_gene, user_gene, power_gene,
              cover, available, eligible, gains, cell_of, arrivals,
              dt, bandwidth, noise_w, pmax, ho_slots, weights,
              lambda0, rho, force_max=False):
    """Decode one slot, repair to idle, then advance all inherited states."""
    S, B = beam_gene.shape
    F = user_gene.shape[2]
    C = assoc.size
    U = queue.size
    accepted = np.full(C, -1, np.int32)
    switching = np.zeros(C, np.bool_)
    repairs = 0
    completed = np.zeros(C, np.bool_)
    failed = np.zeros(C, np.bool_)
    backlog = np.zeros(C, np.bool_)
    for u in range(U):
        if queue[u] > 0:
            backlog[cell_of[u]] = True
    # 先处理到期任务，再检查新的切换启动；业务资源最后解码。
    for c in range(C):
        if target[c] >= 0 and finish[c] <= t:
            s = target[c]
            # 到期先复核覆盖；成功或失败都结束任务并清空目标和计时。
            completed[c] = available[t, s, c]
            failed[c] = not completed[c]
            assoc[c] = s if available[t, s, c] else -1
            target[c] = -1
            finish[c] = -1
        if assoc[c] >= 0 and not available[t, assoc[c], c]:
            assoc[c] = -1
        s = h_gene[c]
        if s != -1:
            # 式（15）：从启动隙到完成隙，每一隙都必须满足小区覆盖。
            qualified = 0 <= s < S and t + ho_slots < available.shape[0]
            if qualified:
                for r in range(t, t + ho_slots + 1):
                    if not available[r, s, c]:
                        qualified = False
            if (not qualified or not backlog[c] or s < 0 or s >= S or target[c] >= 0 or t < next_start[c]
                    or assoc[c] == s or not eligible[t, s, c]):
                repairs += 1
            else:
                accepted[c] = s
                assoc[c] = -1
                target[c] = s
                finish[c] = t + ho_slots
                # C2b：最早可在完成隙再次启动，不额外保护一个业务时隙。
                next_start[c] = t + ho_slots
        switching[c] = target[c] >= 0 and t < finish[c]

    # 按固定编号解码资源；重复小区、重复终端或不合格分配修复为空闲。
    beam = np.full((S, B), -1, np.int32)
    users = np.full((S, B, F), -1, np.int32)
    power = np.zeros((S, B, F), np.float64)
    seen_cell = np.zeros(C, np.bool_)
    seen_user = np.zeros(U, np.bool_)
    for s in range(S):
        for b in range(B):
            c = beam_gene[s, b]
            valid = (0 <= c < C)
            if valid:
                valid = (not seen_cell[c] and assoc[c] == s and not switching[c]
                         and available[t, s, c])
            if not valid:
                if c != -1:
                    repairs += 1
                continue
            # A valid pointing can remain even when no subcarrier is matched.
            # An unmatched pointing still leaves each backlogged user stopped.
            beam[s, b] = c
            seen_cell[c] = True
            for f in range(F):
                u = user_gene[s, b, f]
                p = power_gene[s, b, f]
                valid_u = (0 <= u < U)
                if valid_u:
                    valid_u = (cell_of[u] == c and not seen_user[u]
                               and cover[t, s, u] and queue[u] > 0
                               and np.isfinite(p) and p > 0)
                if not valid_u:
                    if u != -1 or p != 0:
                        repairs += 1
                    continue
                users[s, b, f] = u
                power[s, b, f] = pmax if force_max else min(pmax, p)
                if p > pmax:
                    repairs += 1
                seen_user[u] = True

    # 所有同频激活终端共同决定干扰，按受干扰波束的实际指向计算。
    delivered = np.zeros(U, np.float64)
    capacity = np.zeros(U, np.float64)
    sinr = np.zeros((S, B, F), np.float64)
    interference = np.zeros((S, B, F), np.float64)
    for s in range(S):
        for b in range(B):
            c = beam[s, b]
            if c < 0:
                continue
            for f in range(F):
                u = users[s, b, f]
                if u < 0:
                    continue
                inter = 0.0
                for ss in range(S):
                    for bb in range(B):
                        v = users[ss, bb, f]
                        if v >= 0 and v != u:
                            inter += power[ss, bb, f] * gains[t, s, c, v]
                interference[s, b, f] = inter
                gamma = power[s, b, f] * gains[t, s, c, u] / (noise_w + inter)
                sinr[s, b, f] = gamma
                cap = dt * bandwidth * math.log1p(gamma) / math.log(2.0)
                capacity[u] = cap
                # 有效数据不能超过隙初队列；空余容量不算实际业务收益。
                delivered[u] = min(queue[u], cap)

    served = delivered > 0
    # 式（18）：首次等待也计停传；只要传了正数据，当隙就不计停传。
    stop = (queue > 0) & ~served
    weighted_stop = 0.0
    for u in range(U):
        if stop[u]:
            weighted_stop += weights[u]
    # 按实际时隙和终端权重计罚，重新规划不会重置衰减。
    penalty = dt * lambda0 * rho ** t * weighted_stop
    for u in range(U):
        # 先扣除本隙有效传输，再把新到达数据加入下一隙队列。
        queue[u] = max(0.0, queue[u] - delivered[u]) + arrivals[u]
    return (delivered, capacity, beam, users, power, sinr, interference,
            accepted, switching, completed, failed, stop, served, penalty, repairs)


# 从当前状态的副本出发，评价候选在剩余窗口的收益。
@njit(cache=True)
def evaluate_core(k, h, beam, user, power, q0, a0, target0, finish0, next0,
                  cover, available, eligible, gains, cell_of,
                  dt, bandwidth, noise_w, pmax, L, weights, lambda0, rho,
                  force_max=False):
    # 候选评价只修改副本，不能污染已经执行的真实系统状态。
    q, a = q0.copy(), a0.copy()
    target, finish, next_start = target0.copy(), finish0.copy(), next0.copy()
    # 未来业务统一预测为零，实际到达在逐隙执行时加入。
    zero = np.zeros(q.size, np.float64)
    fitness, repairs = 0.0, 0
    for j in range(h.shape[0]):
        result = step_core(k + j, q, a, target, finish, next_start,
                           h[j], beam[j], user[j], power[j], cover, available,
                           eligible, gains, cell_of, zero, dt, bandwidth,
                           noise_w, pmax, L, weights, lambda0, rho, force_max)
        fitness += np.sum(result[0]) - result[13]
        repairs += result[14]
    return fitness, repairs


# 用相同物理模型和初始状态评价每个遗传算法个体。
@njit(cache=True)
def evaluate_population(k, hs, bs, us, ps, q, a, target, finish, nxt,
                        cover, available, eligible, gains, cell_of,
                        dt, bandwidth, noise, pmax, L, weights, lam, rho, force_max):
    fitness = np.empty(hs.shape[0], np.float64)
    repairs = np.empty(hs.shape[0], np.int64)
    for i in range(hs.shape[0]):
        fitness[i], repairs[i] = evaluate_core(k, hs[i], bs[i], us[i], ps[i],
            q, a, target, finish, nxt, cover, available, eligible,
            gains, cell_of, dt, bandwidth, noise, pmax, L, weights, lam, rho, force_max)
    return fitness, repairs


# 统一打包物理参数；噪声由 G/T 与子载波带宽换算。
def physical_args(scene):
    cfg = scene.cfg
    noise = 1.380649e-23 * 10 ** ((cfg.rx_gain_dbi - cfg.gt_dbk) / 10) * cfg.subcarrier_bw_hz
    return (scene.cover, scene.available, scene.eligible, scene.gains, scene.cell_of,
            cfg.dt, cfg.subcarrier_bw_hz, noise, cfg.power_max_w, cfg.ho_slots,
            np.asarray(cfg.terminal_weights if cfg.terminal_weights is not None else [1.0] * cfg.users, dtype=np.float64), cfg.lambda0_bps, cfg.rho)


# 执行当前首隙，写回真实状态，并加入本隙真实到达。
def execute_slot(scene, state, t, chromosome, arrivals=None, force_max=False):
    args = physical_args(scene)
    arrival = scene.arrivals[t] if arrivals is None else arrivals
    return step_core(t, state.queue, state.association, state.target, state.finish,
                     state.next_start_after,
                     chromosome.h[0], chromosome.beam[0], chromosome.user[0],
                     chromosome.power[0], *args[:5], arrival, *args[5:], force_max)


# 计算候选适应度；无惩罚消融只在搜索时把 λ 置零。
def fitness(scene, state, k, chromosome, penalize=True, force_max=False):
    args = list(physical_args(scene))
    if not penalize:
        args[-2] = 0.0
    return evaluate_core(k, chromosome.h, chromosome.beam, chromosome.user, chromosome.power,
        state.queue, state.association, state.target, state.finish, state.next_start_after,
        *args, force_max)
