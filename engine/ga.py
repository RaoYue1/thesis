"""联合遗传算法：每个候选方案覆盖当前及剩余时隙。"""
import numpy as np
from numba import njit

from .models import Chromosome
from .physics import evaluate_population, execute_slot, physical_args, step_core
from .rules import _remaining, repair_plan, rule_plan

# 逐隙修复候选方案。前一隙的切换和传输会影响后一隙的可行分配。
@njit(cache=True)
def _complete(k, h, beam, users, power, q0, a0, target0, finish0, next0,
              cover, available, eligible, gains, cell_of,
              dt, bandwidth, noise, pmax, L, weights, lam, rho):
    """Repair invalid positive proposals; preserve intentional idle/zero power.

First decode on a copy to learn effective association/completion. Replace
invalid positive pointings/matches with eligible unused alternatives, then
execute once from the original shadow state. This never changes real state.
    """
    q, a, target, finish, nxt = q0.copy(), a0.copy(), target0.copy(), finish0.copy(), next0.copy()
    zero = np.zeros(q.size)
    H, S, B, F = users.shape
    C, U = a.size, q.size
    repairs = 0
    for j in range(H):
        t = k+j
        qq, aa, tt, ff, nn = q.copy(), a.copy(), target.copy(), finish.copy(), nxt.copy()
        probe = step_core(t, qq, aa, tt, ff, nn, h[j], beam[j], users[j], power[j],
                          cover, available, eligible, gains, cell_of, zero,
                          dt, bandwidth, noise, pmax, L, weights, lam, rho, False)
        repairs += probe[14]
        bb, uu, pp = probe[2], probe[3], probe[4]
        used_c, used_u = np.zeros(C, np.bool_), np.zeros(U, np.bool_)
        for s in range(S):
            for b in range(B):
                if bb[s,b] >= 0:
                    used_c[bb[s,b]] = True
                for f in range(F):
                    if uu[s,b,f] >= 0:
                        used_u[uu[s,b,f]] = True
        for s in range(S):
            for b in range(B):
                rebuilt = False
                if bb[s,b] < 0 and beam[j,s,b] >= 0:
                    chosen, score = -1, -1.0
                    for c in range(C):
                        if used_c[c] or aa[c] != s or probe[8][c] or not available[t,s,c]:
                            continue
                        value = 0.0
                        for u in range(U):
                            if cell_of[u] == c and cover[t,s,u] and q[u] > 0:
                                value += q[u]
                        if value > score and value > 0:
                            chosen, score = c, value
                    if chosen >= 0:
                        bb[s,b] = chosen
                        used_c[chosen] = True
                        rebuilt = True
                c = bb[s,b]
                if c < 0:
                    continue
                for f in range(F):
                    # A deliberate empty resource or zero-power action remains
                    # a valid option; repair must not force a full-load policy.
                    wanted = rebuilt or (users[j,s,b,f] >= 0 and power[j,s,b,f] > 0)
                    if uu[s,b,f] >= 0 or not wanted:
                        continue
                    chosen, score = -1, -1.0
                    for u in range(U):
                        if cell_of[u] == c and not used_u[u] and cover[t,s,u] and q[u] > score and q[u] > 0:
                            chosen, score = u, q[u]
                    if chosen >= 0:
                        uu[s,b,f] = chosen
                        pp[s,b,f] = pmax
                        used_u[chosen] = True
        result = step_core(t, q, a, target, finish, nxt, probe[7], bb, uu, pp,
                           cover, available, eligible, gains, cell_of, zero,
                           dt, bandwidth, noise, pmax, L, weights, lam, rho, False)
        h[j], beam[j], users[j], power[j] = result[7], result[2], result[3], result[4]
    return h, beam, users, power, repairs


# 复制候选的四组数组再修复，保留原方案供搜索继续使用。
def complete_plan(scene, state, k, plan):
    out = _complete(k, plan.h.copy(), plan.beam.copy(), plan.user.copy(), plan.power.copy(),
                    state.queue, state.association, state.target, state.finish, state.next_start_after,
                    *physical_args(scene))
    return Chromosome(*out[:4]), int(out[4])


# 在状态副本上预演候选前几隙，得到变异位置之前的预计状态。
def _before(scene, state, k, plan, offset):
    shadow = state.copy()
    zero = np.zeros(scene.cfg.users)
    for j in range(offset):
        suffix = Chromosome(plan.h[j:j+1], plan.beam[j:j+1], plan.user[j:j+1], plan.power[j:j+1])
        execute_slot(scene, shadow, k+j, suffix, arrivals=zero)
    return shadow


def _effective(scene, shadow, slot):
    a = shadow.association.copy()
    for c in range(a.size):
        if shadow.target[c] >= 0:
            s = shadow.target[c]
            a[c] = s if shadow.finish[c] <= slot and scene.available[slot,s,c] else -1
        if a[c] >= 0 and not scene.available[slot,a[c],c]:
            a[c] = -1
    return a


# 变异就是对一份候选计划做一次小改动，例如调功率、换子载波或改服务小区。
def small_move(scene, state, k, parent, rng, kind=None):
    """One meaningful local change, followed later by chronological repair."""
    plan = parent.copy()
    H, S, B, F = plan.user.shape
    cfg = scene.cfg
    if kind is None:
        kind = ("power", "tone", "user", "cell", "handover", "off")[int(rng.choice(6, p=[.30,.25,.20,.12,.08,.05]))]
    active = np.argwhere(plan.user >= 0)
    # 功率变异按比例调整已激活链路，同时把新值限制在允许范围。
    if kind == "power" and len(active):
        pos = tuple(int(x) for x in active[int(rng.integers(len(active)))])
        factor = float(rng.choice(np.array([.25,.5,.8,1.2,1.5])))
        plan.power[pos] = min(cfg.power_max_w, max(.001*cfg.power_max_w, plan.power[pos]*factor))
    elif kind == "tone":
        blocks = np.argwhere((plan.user >= 0).sum(axis=-1) >= 2)
        if len(blocks):
            block = tuple(int(x) for x in blocks[int(rng.integers(len(blocks)))])
            first, second = rng.choice(np.flatnonzero(plan.user[block] >= 0), 2, replace=False)
            a, b = block+(int(first),), block+(int(second),)
            plan.user[a], plan.user[b] = plan.user[b], plan.user[a]
            plan.power[a], plan.power[b] = plan.power[b], plan.power[a]
    elif kind == "user" and len(active):
        j,s,b,f = [int(x) for x in active[int(rng.integers(len(active)))]]
        c = plan.beam[j,s,b]
        used = set(int(u) for u in plan.user[j].flat if u >= 0)
        pool = [int(u) for u in np.flatnonzero((scene.cell_of == c) & scene.cover[k+j,s]) if int(u) not in used]
        if pool:
            plan.user[j,s,b,f] = pool[int(rng.integers(len(pool)))]
    elif kind == "cell":
        j,s,b = int(rng.integers(H)), int(rng.integers(S)), int(rng.integers(B))
        shadow = _before(scene, state, k, parent, j)
        assoc = _effective(scene, shadow, k+j)
        used = set(int(c) for c in plan.beam[j].flat if c >= 0)
        pool = [int(c) for c in np.flatnonzero(assoc == s) if int(c) not in used]
        if pool:
            c = pool[int(rng.integers(len(pool)))]
            plan.beam[j,s,b] = c
            plan.user[j,s,b] = -1
            plan.power[j,s,b] = 0
            members = np.flatnonzero((scene.cell_of == c) & scene.cover[k+j,s] & (shadow.queue > 0))
            members = rng.permutation(members)[:F]
            plan.user[j,s,b,:len(members)] = members
            plan.power[j,s,b,:len(members)] = cfg.power_max_w
    elif kind == "handover" and H > cfg.ho_slots:
        j = int(rng.integers(H-cfg.ho_slots))
        shadow = _before(scene, state, k, parent, j)
        assoc = _effective(scene, shadow, k+j)
        pairs = [(int(c),int(s)) for s,c in np.argwhere(scene.eligible[k+j])
                 if assoc[c] != s and not (shadow.target[c] >= 0 and shadow.finish[c] > k+j)
                 and shadow.next_start_after[c] <= k+j
                 and np.any(shadow.queue[scene.cell_of == c] > 0)]
        if pairs:
            c,s = pairs[int(rng.integers(len(pairs)))]
            plan.h[j,c] = s
            # Couple the changed association to a proposed service block after
            # completion. The chronological repair resolves resource conflicts.
            b = int(rng.integers(B))
            for r in range(j+cfg.ho_slots, H):
                for ss in range(S):
                    for bb in range(B):
                        if plan.beam[r,ss,bb] == c:
                            plan.beam[r,ss,bb] = -1
                            plan.user[r,ss,bb] = -1
                            plan.power[r,ss,bb] = 0
                plan.beam[r,s,b] = c
                plan.user[r,s,b] = -1
                plan.power[r,s,b] = 0
                members = rng.permutation(np.flatnonzero((scene.cell_of == c) & scene.cover[k+r,s]))[:F]
                plan.user[r,s,b,:len(members)] = members
                plan.power[r,s,b,:len(members)] = cfg.power_max_w
    elif kind == "off" and len(active):
        pos = tuple(int(x) for x in active[int(rng.integers(len(active)))])
        plan.user[pos], plan.power[pos] = -1, 0
    return plan


# 交叉就是把两份计划分段拼接。只剩一隙时，保留第一份的离散分配并混合功率。
def _cross(first, second, rng):
    child = first.copy()
    H = child.h.shape[0]
    if H > 1:
        cut = int(rng.integers(1,H))
        child.h[cut:] = second.h[cut:]
        child.beam[cut:] = second.beam[cut:]
        child.user[cut:] = second.user[cut:]
        child.power[cut:] = second.power[cut:]
    else:
        # Keep the coupled discrete state when there is no time boundary.
        mask = rng.random(child.power.shape) < .5
        child.power[mask] = second.power[mask]
    return child


# 做一轮 GA 搜索。k 是实际时隙编号，个体是一份从 k 到最后一隙的调度计划。
def optimize(scene, state, k, rng, previous=None, remaining=None):
    cfg = scene.cfg
    if remaining is None:
        remaining = _remaining(scene.available)
    # 用队列优先、贪心、轮询和适用的上一轮计划提供初始候选。
    seeds = [rule_plan(scene,state,k,name,remaining) for name in ("queue","greedy","round_robin")]
    if previous is not None and previous.h.shape[0] == cfg.slots-k:
        seeds.append(repair_plan(scene,state,k,previous))
    population = [p.copy() for p in seeds[:cfg.population]]
    origins = ["rule_or_previous"]*len(population)
    proposal_repairs = 0
    # 扰动已有方案，直到凑齐第一代个体。每个个体仍是一份完整的剩余窗口计划。
    while len(population) < cfg.population:
        base = seeds[int(rng.integers(len(seeds)))]
        proposal = small_move(scene,state,k,base,rng)
        child, count = complete_plan(scene,state,k,proposal)
        population.append(child)
        origins.append("initial_small_move")
        proposal_repairs += count
    history, best, best_value, stalled = [], population[0].copy(), -np.inf, 0
    # 第 0 代是初始种群。每一代对所有个体打分；若 k=0 且总窗口为 20 隙，每个个体预演 20 隙。
    for generation in range(cfg.generations+1):
        # 所有候选从同一个真实状态的副本出发。预测用已知队列，未来到达按零处理。
        values, repairs = evaluate_population(k,np.stack([p.h for p in population]),np.stack([p.beam for p in population]),
                                             np.stack([p.user for p in population]),np.stack([p.power for p in population]),
                                             state.queue,state.association,state.target,state.finish,state.next_start_after,
                                             *physical_args(scene),False)
        index = int(np.argmax(values))
        delta = values[index]-best_value
        significant = delta > cfg.relative_tolerance*max(1.,abs(best_value)) if np.isfinite(best_value) else True
        if values[index] > best_value:
            best, best_value = population[index].copy(), float(values[index])
        stalled = 0 if significant else stalled+1
        # 收敛图的两条线来自这里：截至此代的历史最好分数、此代种群的平均分数。
        history.append(dict(slot=k,generation=generation,best_fitness_bits=best_value,
                            mean_fitness_bits=float(values.mean()),repairs=int(repairs.sum()),
                            proposal_repairs=proposal_repairs,fitness_evaluations=(generation+1)*cfg.population,
                            best_origin=origins[index],search_variant="improved"))
        # 达到代数上限，或连续多代没有足够改善，就结束本次搜索。
        if generation == cfg.generations or stalled >= cfg.stall_generations:
            break
        order = np.argsort(-values,kind="stable")
        elite_count = max(1,min(cfg.elites,cfg.population-1))
        # 精英保留：先把本代成绩最好的几份计划原样传到下一代。
        children = [population[int(i)].copy() for i in order[:elite_count]]
        next_origins = ["elite"]*len(children)
        local_count = min(cfg.population-len(children),max(2,cfg.population//3))
        proposal_repairs = 0
        while len(children) < cfg.population:
            # 改进版给部分名额做精英附近的小步搜索，主要试调功率和换频。
            if len(children) < elite_count+local_count:
                kind = "power" if (len(children)-elite_count)%3 != 2 else "tone"
                proposal = small_move(scene,state,k,best,rng,kind)
                origin = "elite_local_"+kind
            else:
                # 其余名额通过锦标赛选父代，再按概率交叉、变异。
                a = rng.integers(cfg.population,size=cfg.tournament)
                b = rng.integers(cfg.population,size=cfg.tournament)
                first = population[int(a[np.argmax(values[a])])]
                second = population[int(b[np.argmax(values[b])])]
                proposal = _cross(first,second,rng) if rng.random() < cfg.crossover else first.copy()
                if rng.random() < min(1.,cfg.mutation*(cfg.slots-k)):
                    proposal = small_move(scene,state,k,proposal,rng)
                origin = "selected_crossover_move"
            child, count = complete_plan(scene,state,k,proposal)
            proposal_repairs += count
            children.append(child)
            next_origins.append(origin)
        population, origins = children, next_origins
    # 返回最佳计划和逐代记录。真实执行循环只执行这份计划的首隙。
    return best, history
