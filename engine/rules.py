"""基础贪心、轮询，以及为 GA 生成可行初始计划的规则。"""
import math

import numpy as np
from numba import njit

from .models import Chromosome
from .physics import execute_slot, physical_args, step_core

# 反向累加每条星区链路从当前隙起还剩多少连续覆盖时隙。
@njit(cache=True)
def _remaining(available):
    result = np.zeros(available.shape, np.int32)
    for t in range(available.shape[0] - 1, -1, -1):
        for s in range(available.shape[1]):
            for c in range(available.shape[2]):
                if available[t, s, c]:
                    result[t, s, c] = 1
                    if t + 1 < available.shape[0]:
                        result[t, s, c] += result[t + 1, s, c]
    return result


# 生成贪心、轮询或队列优先规则方案，并逐隙保持可执行。
@njit(cache=True)
def _rule_plan(k, horizon, B, F, q0, a0, target0, finish0, next0,
               cover, available, eligible, gains, cell_of, remaining,
               dt, bandwidth, noise, pmax, L, weights, lambda0, rho, mode):
    """mode 0=instantaneous incremental throughput; 1=RR; 2=queue-first/RVT."""
    S, C, U = available.shape[1], available.shape[2], q0.size
    h = np.full((horizon, C), -1, np.int32)
    beam = np.full((horizon, S, B), -1, np.int32)
    user = np.full((horizon, S, B, F), -1, np.int32)
    power = np.zeros((horizon, S, B, F), np.float64)
    q, a, tar, fin, nxt = q0.copy(), a0.copy(), target0.copy(), finish0.copy(), next0.copy()
    zero = np.zeros(U, np.float64)
    for j in range(horizon):
        t = k + j
        # Project inherited completions BEFORE choosing this slot's commands.
        effective = a.copy()
        for c in range(C):
            if tar[c] >= 0:
                effective[c] = tar[c] if fin[c] <= t and available[t, tar[c], c] else -1
            if effective[c] >= 0 and not available[t, effective[c], c]:
                effective[c] = -1
            pending = tar[c] >= 0 and fin[c] > t
            if pending or t < nxt[c]:
                continue
            current = effective[c]
            best, best_score = -1, -1.0
            for s in range(S):
                if not eligible[t, s, c]:
                    continue
                if mode == 0:
                    score = 0.0
                    for u in range(U):
                        if cell_of[u] == c and cover[t, s, u]:
                            score = max(score, gains[t, s, c, u])
                else:
                    score = float(remaining[t, s, c])
                if score > best_score:
                    best, best_score = s, score
            trigger = current < 0
            if current >= 0 and best >= 0 and best != current:
                if mode == 0:
                    current_gain = 0.0
                    for u in range(U):
                        if cell_of[u] == c and cover[t, current, u]:
                            current_gain = max(current_gain, gains[t, current, c, u])
                    trigger = best_score > current_gain * 10 ** (3.0 / 10.0)
                # Initiate at last L-slot opportunity before current coverage ends.
                trigger = trigger or remaining[t, current, c] <= L
            if trigger and best >= 0 and best != current:
                h[j, c] = best
                effective[c] = -1
        # Pick at most B cells on each satellite. Labels are canonical beam IDs.
        cell_score = np.full(C, -1.0, np.float64)
        for c in range(C):
            s = effective[c]
            if s < 0:
                continue
            has_backlog = False
            for u in range(U):
                if cell_of[u] == c and q[u] > 0 and cover[t, s, u]:
                    has_backlog = True
                    break
            if not has_backlog:
                continue
            if mode == 1:
                cell_score[c] = float(C - ((c - t) % C))
            else:
                for u in range(U):
                    if cell_of[u] == c and cover[t, s, u] and q[u] > 0:
                        if mode == 2:
                            cell_score[c] = max(0.0, cell_score[c]) + q[u]
                        else:
                            cap = dt * bandwidth * math.log1p(pmax * gains[t, s, c, u] / noise) / math.log(2.)
                            cell_score[c] = max(0.0, cell_score[c]) + min(q[u], cap)
        chosen = np.zeros(C, np.bool_)
        for s in range(S):
            for b in range(B):
                c_best, value = -1, -1.0
                for c in range(C):
                    if effective[c] == s and not chosen[c] and cell_score[c] > value:
                        c_best, value = c, cell_score[c]
                if c_best >= 0 and value > 0:
                    beam[j, s, b] = c_best
                    chosen[c_best] = True
        used = np.zeros(U, np.bool_)
        for s in range(S):
            for b in range(B):
                c = beam[j, s, b]
                if c < 0:
                    continue
                for f in range(F):
                    best_u, best_value = -1, 0.0
                    for u in range(U):
                        if cell_of[u] != c or used[u] or not cover[t, s, u] or q[u] <= 0:
                            continue
                        if mode == 1:
                            val = float(U - ((u - t * F) % U))
                        elif mode == 2:
                            val = q[u]
                        else:
                            inter = 0.0
                            for ss in range(S):
                                for bb in range(B):
                                    v = user[j, ss, bb, f]
                                    if v >= 0:
                                        inter += pmax * gains[t, s, c, v]
                            val = min(q[u], dt * bandwidth * math.log1p(pmax * gains[t, s, c, u] / (noise + inter)) / math.log(2.))
                            # Account for damage to ALL already chosen same-tone links.
                            for ss in range(S):
                                for bb in range(B):
                                    v = user[j, ss, bb, f]
                                    if v < 0:
                                        continue
                                    cc = beam[j, ss, bb]
                                    old_inter = 0.0
                                    for sss in range(S):
                                        for bbb in range(B):
                                            w = user[j, sss, bbb, f]
                                            if w >= 0 and w != v:
                                                old_inter += pmax * gains[t, ss, cc, w]
                                    desired = pmax * gains[t, ss, cc, v]
                                    before = min(q[v], dt * bandwidth * math.log1p(desired / (noise + old_inter)) / math.log(2.))
                                    after = min(q[v], dt * bandwidth * math.log1p(desired / (noise + old_inter + pmax * gains[t, ss, cc, u])) / math.log(2.))
                                    val -= before - after
                        if val > best_value:
                            best_u, best_value = u, val
                    if best_u >= 0:
                        user[j, s, b, f] = best_u
                        power[j, s, b, f] = pmax
                        used[best_u] = True
        out = step_core(t, q, a, tar, fin, nxt, h[j], beam[j], user[j],
                         power[j], cover, available, eligible, gains, cell_of, zero,
                         dt, bandwidth, noise, pmax, L, weights, lambda0, rho, False)
        # Keep the repaired seed, not a sequence of impossible candidate commands.
        h[j], beam[j], user[j], power[j] = out[7], out[2], out[3], out[4]
    return h, beam, user, power


# 把规则名称转换成内部编号，再生成剩余窗口方案。
def rule_plan(scene, state, k, mode="greedy", remaining=None):
    cfg = scene.cfg
    if remaining is None:
        remaining = _remaining(scene.available)
    modes = {"greedy": 0, "round_robin": 1, "queue": 2}
    args = physical_args(scene)
    return Chromosome(*_rule_plan(k, cfg.slots - k, cfg.beams, cfg.subcarriers,
        state.queue, state.association, state.target, state.finish, state.next_start_after,
        *args[:5], remaining, *args[5:], modes[mode]))


# 按同一解码器重放候选，保留实际可执行的指令。
def repair_plan(scene, state, k, chrom):
    """Materialize exactly the feasible plan used by the fitness calculation."""
    fixed, shadow = chrom.copy(), state.copy()
    zero = np.zeros(scene.cfg.users)
    for j in range(chrom.h.shape[0]):
        suffix = Chromosome(chrom.h[j:j + 1], chrom.beam[j:j + 1],
                            chrom.user[j:j + 1], chrom.power[j:j + 1])
        out = execute_slot(scene, shadow, k + j, suffix, arrivals=zero)
        fixed.h[j], fixed.beam[j], fixed.user[j], fixed.power[j] = out[7], out[2], out[3], out[4]
    return fixed


# Numba 把数值循环编译后再执行。下面的基础贪心只构造当前这一隙的方案。
@njit(cache=True)
def _basic(k, B, F, q0, a0, target0, finish0, next0, cover, available, eligible, gains, cell_of, remaining,
           dt, bandwidth, noise, pmax, L, weights, lam, rho):
    # S、C、U 分别是卫星、小区、终端数。-1 表示没有分配，0 W 表示没有发射。
    S, C, U = available.shape[1], available.shape[2], q0.size
    h = np.full((1, C), -1, np.int32)
    beam = np.full((1, S, B), -1, np.int32)
    user = np.full((1, S, B, F), -1, np.int32)
    power = np.zeros((1, S, B, F))
    q, a, tar, fin, nxt = q0.copy(), a0.copy(), target0.copy(), finish0.copy(), next0.copy()
    effective = a.copy()
    # 先更新当前可用的卫星关联，再根据链路强弱和剩余覆盖决定是否建议切换。
    for c in range(C):
        if tar[c] >= 0:
            effective[c] = tar[c] if fin[c] <= k and available[k, tar[c], c] else -1
        if effective[c] >= 0 and not available[k, effective[c], c]:
            effective[c] = -1
        if (tar[c] >= 0 and fin[c] > k) or k < nxt[c]:
            continue
        current = effective[c]
        best, best_gain = -1, -1.
        for s in range(S):
            if not eligible[k, s, c]:
                continue
            value = 0.
            for u in range(U):
                if cell_of[u] == c and cover[k, s, u]:
                    value = max(value, gains[k, s, c, u])
            if value > best_gain:
                best, best_gain = s, value
        trigger = current < 0
        if current >= 0 and best >= 0 and best != current:
            current_gain = 0.
            for u in range(U):
                if cell_of[u] == c and cover[k, current, u]:
                    current_gain = max(current_gain, gains[k, current, c, u])
            trigger = best_gain > current_gain * 10**.3 or remaining[k, current, c] <= L
        if trigger and best >= 0 and best != current:
            h[0, c] = best
            effective[c] = -1
    # 基础贪心先给小区打分：把单个终端估计能发的数据相加。
    score = np.full(C, -1.)
    for c in range(C):
        s = effective[c]
        if s < 0:
            continue
        for u in range(U):
            if cell_of[u] == c and cover[k, s, u] and q[u] > 0:
                capacity = dt * bandwidth * math.log1p(pmax * gains[k, s, c, u] / noise) / math.log(2.)
                score[c] = max(0., score[c]) + min(q[u], capacity)
    used_cells = np.zeros(C, np.bool_)
    used_users = np.zeros(U, np.bool_)
    for s in range(S):
        for b in range(B):
            # 每根波束挑该卫星下得分最高、还没分配波束的小区。
            c_best, value = -1, -1.
            for c in range(C):
                if effective[c] == s and not used_cells[c] and score[c] > value:
                    c_best, value = c, score[c]
            if c_best < 0 or value <= 0:
                continue
            c = c_best
            beam[0, s, b] = c
            used_cells[c] = True
            for f in range(F):
                chosen, best_value = -1, 0.
                for u in range(U):
                    if cell_of[u] != c or used_users[u] or not cover[k, s, u] or q[u] <= 0:
                        continue
                    # 基础贪心按单链路的估计传输量排序，执行时仍会计算实际同频干扰。
                    capacity = dt * bandwidth * math.log1p(pmax * gains[k, s, c, u] / noise) / math.log(2.)
                    value = min(q[u], capacity)
                    if value > best_value:
                        chosen, best_value = u, value
                # 把子载波给最合适的可用终端，以满功率发射。当前时隙一个终端至多分一次。
                if chosen >= 0:
                    user[0, s, b, f] = chosen
                    power[0, s, b, f] = pmax
                    used_users[chosen] = True
    # 在状态副本上过一遍物理核，将无效分配修正为空闲。
    out = step_core(k, q, a, tar, fin, nxt, h[0], beam[0], user[0], power[0], cover, available,
                    eligible, gains, cell_of, np.zeros(U), dt, bandwidth, noise, pmax, L, weights, lam, rho, False)
    h[0], beam[0], user[0], power[0] = out[7], out[2], out[3], out[4]
    return h, beam, user, power


def basic_plan(scene, state, slot, remaining=None):
    if remaining is None:
        remaining = _remaining(scene.available)
    args = physical_args(scene)
    return Chromosome(*_basic(slot, scene.cfg.beams, scene.cfg.subcarriers, state.queue,
                              state.association, state.target, state.finish, state.next_start_after,
                              *args[:5], remaining, *args[5:]))


# 轮询基线走 _rule_plan(..., mode=1)，按时隙轮换小区和终端的排序起点。
def rr_plan(scene, state, slot, remaining=None):
    if remaining is None:
        remaining = _remaining(scene.available)
    args = physical_args(scene)
    return Chromosome(*_rule_plan(slot, 1, scene.cfg.beams, scene.cfg.subcarriers, state.queue,
                                  state.association, state.target, state.finish, state.next_start_after,
                                  *args[:5], remaining, *args[5:], 1))
