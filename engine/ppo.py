"""最终 PPO 调度：生成初案，协调资源，再精修连续功率。"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .physics import execute_slot, physical_args
from .policy import members_for
from .resources import exchange_tones, optimize_powers, scan_resources
from .rules import basic_plan

@dataclass(frozen=True)
class SearchOptions:
    power_levels: tuple[float, ...]
    beam_rounds: int
    tone_passes: int
    power_sweeps: int


class PpoScheduler:
    """一次运行对应一个调度器，连续停传计数从零开始。"""

    def __init__(self, policy, options, users):
        self.policy = policy
        self.options = options
        self.age = np.zeros(users, np.int32)
        self.zero_arrivals = np.zeros(users)

    def choose(self, scene, state, slot, remaining):
        # PPO 提供初案，资源搜索与连续功率使用同一份隙初状态。
        proposal = self.policy.propose(scene, state, slot, self.age, remaining)
        coordinated = self.coordinate(scene, state, slot, proposal, remaining)
        plan = self.refine_power(scene, state, slot, coordinated)
        # 用副本计算连续停传计数。真实队列由外层逐隙执行推进。
        stopped = execute_slot(scene, state.copy(), slot, plan, arrivals=self.zero_arrivals)[11]
        self.age = np.where(stopped, self.age + 1, 0)
        return plan

    def refine_resources(self, scene, state, slot, plan):
        """先按净收益重新分配终端，再试着把较弱的波束换到其他小区。"""
        cfg = scene.cfg
        args = physical_args(scene)
        empty_arrivals = np.zeros(cfg.users)
        members = np.full((cfg.cells, cfg.users_per_cell), -1, np.int32)
        for c, ids in enumerate(members_for(scene)):
            members[c, :len(ids)] = ids
        credit = cfg.dt * cfg.lambda0_bps * cfg.rho ** slot * args[10]
        guard = self.zero_arrivals  # 此搜索阶段按物理净收益比较，没有额外等待权重。
        factors = np.asarray(self.options.power_levels)
        order = np.arange(cfg.satellites * cfg.beams)

        def allocate(proposal, indices):
            proposal.user[0], proposal.power[0] = scan_resources(proposal.user[0], proposal.power[0],
                proposal.beam[0], members, scene.cover[slot], scene.gains[slot], state.queue, args[7],
                cfg.dt * cfg.subcarrier_bw_hz / np.log(2.), cfg.power_max_w, factors, credit, guard, indices)

        def evaluate(proposal):
            shadow = state.copy()
            execution = execute_slot(scene, shadow, slot, proposal, arrivals=empty_arrivals)
            if execution[14]:
                raise AssertionError('A local-search proposal required a feasibility repair')
            raw = float(execution[0].sum() - execution[13])
            return raw, execution[0], shadow.association

        def better(candidate, incumbent):
            return candidate[0] > incumbent[0] + 1e-5

        best = plan
        stats = evaluate(best)
        candidate = best.copy()
        allocate(candidate, order)
        score = evaluate(candidate)
        if better(score, stats):
            best, stats = candidate, score

        if self.options.beam_rounds:
            cell_of = scene.cell_of
            queue = state.queue
            for s in range(cfg.satellites):
                possible = [int(c) for c in np.flatnonzero(stats[2] == s) if np.any(
                    (queue[members[c]] > 0) & scene.cover[slot, s, members[c]])]
                standalone = {}
                for c in possible:
                    ids = members[c]
                    gain = scene.gains[slot, s, c, ids]
                    cap = cfg.dt * cfg.subcarrier_bw_hz * np.log2(1 + cfg.power_max_w * gain / args[7])
                    offers = (np.minimum(queue[ids], cap) + credit[ids]) * (
                        (queue[ids] > 0) & scene.cover[slot, s, ids])
                    standalone[c] = np.sort(offers)[-cfg.subcarriers:].sum()
                for _ in range(self.options.beam_rounds):
                    unused = [c for c in possible if c not in best.beam[0, s]]
                    unused.sort(key=standalone.get, reverse=True)
                    pointing = best.beam[0, s]
                    beam_order = sorted(range(cfg.beams), key=lambda b: stats[1][cell_of == pointing[b]].sum())
                    chosen, chosen_stats = best, stats
                    for b in beam_order[:2]:
                        for c in unused[:3]:
                            candidate = best.copy()
                            candidate.beam[0, s, b] = c
                            candidate.user[0, s, b] = -1
                            candidate.power[0, s, b] = 0.
                            allocate(candidate, np.array([s * cfg.beams + b]))
                            score = evaluate(candidate)
                            if better(score, chosen_stats):
                                chosen, chosen_stats = candidate, score
                    if chosen is best:
                        break
                    best, stats = chosen, chosen_stats
        candidate = best.copy()
        allocate(candidate, order[::-1].copy())
        score = evaluate(candidate)
        if better(score, stats):
            best = candidate
        return best

    def refine_tones(self, scene, state, slot, plan):
        """保留已选终端，调整它们使用的子载波和档位功率。"""
        incumbent = self.refine_resources(scene, state, slot, plan)
        cfg = scene.cfg
        params = physical_args(scene)
        credit = cfg.dt * cfg.lambda0_bps * cfg.rho ** slot * params[10]
        levels = cfg.power_max_w * np.asarray(self.options.power_levels)
        users, powers, moves = exchange_tones(incumbent.user[0], incumbent.power[0], incumbent.beam[0],
            scene.gains[slot], state.queue, params[7], cfg.dt * cfg.subcarrier_bw_hz / np.log(2.),
            credit, levels, self.options.tone_passes, True)
        if moves == 0:
            return incumbent
        candidate = incumbent.copy()
        candidate.user[0], candidate.power[0] = users, powers
        zero = np.zeros(cfg.users)
        exact_before = execute_slot(scene, state.copy(), slot, incumbent, arrivals=zero)
        exact_after = execute_slot(scene, state.copy(), slot, candidate, arrivals=zero)
        if exact_after[14]:
            raise AssertionError('A tone exchange required feasibility repair')
        # Confirm the full physical calculation, independently of marginal search arithmetic.
        if exact_after[0].sum() - exact_after[13] < exact_before[0].sum() - exact_before[13] - 1e-5:
            raise AssertionError('A tone exchange reduced the physical objective')
        np.testing.assert_array_equal(exact_after[11], exact_before[11])
        return candidate

    def coordinate(self, scene, state, slot, plan, remaining):
        cfg = scene.cfg
        zero = np.zeros(cfg.users)

        # 对每份备选调度做一次完整物理计算。用同一状态副本，得分为本隙传输量减惩罚。
        def evaluate(candidate):
            shadow = state.copy()
            executed = execute_slot(scene, shadow, slot, candidate, arrivals=zero)
            if executed[14]:
                raise AssertionError('Invalid candidate entered the coupled search')
            return float(executed[0].sum() - executed[13]), executed[0], shadow.association

        def improves(left, right):
            return left[0] > right[0] + 1e-5

        # 两份初案都经过相同的资源和子载波搜索，再用净收益选更好的。
        best = self.refine_tones(scene, state, slot, plan)
        score = evaluate(best)
        # 基础贪心提供第二个起点。
        greedy = basic_plan(scene, state, slot, remaining)
        alternative = self.refine_tones(scene, state, slot, greedy)
        other_score = evaluate(alternative)
        if improves(other_score, score):
            best, score = alternative, other_score

        params = physical_args(scene)
        gains, cover = scene.gains[slot], scene.cover[slot]
        noise, queue = params[7], state.queue
        bandwidth_time = cfg.dt * cfg.subcarrier_bw_hz / np.log(2.)
        credit = cfg.dt * cfg.lambda0_bps * cfg.rho ** slot * params[10]
        factors = np.linspace(.125, 1., 8)
        members = np.full((cfg.cells, cfg.users_per_cell), -1, np.int32)
        terminals_by_cell = members_for(scene)
        for cell, ids in enumerate(terminals_by_cell):
            members[cell, :len(ids)] = ids

        # 波束指向确定后，按传入的顺序为它们重新分配终端和功率。
        def allocate(candidate, order):
            candidate.user[0], candidate.power[0] = scan_resources(candidate.user[0], candidate.power[0],
                candidate.beam[0], members, cover, gains, queue, noise, bandwidth_time, cfg.power_max_w,
                factors, credit, zero, np.asarray(order, dtype=np.int64))

        # 在目前最好方案的副本上改指定波束的服务小区，清空旧分配，再重新分资源。
        def replace_beams(moves):
            candidate = best.copy()
            order = []
            for satellite, beam, cell in moves:
                candidate.beam[0, satellite, beam] = cell
                candidate.user[0, satellite, beam] = -1
                candidate.power[0, satellite, beam] = 0.
                order.append(satellite * cfg.beams + beam)
            # Vacate both old beams before filling either new one.
            allocate(candidate, order)
            return candidate

        moves = []
        for sat in range(cfg.satellites):
            available = []
            for c in np.flatnonzero(score[2] == sat):
                if c in best.beam[0, sat]:
                    continue
                ids = terminals_by_cell[c]
                eligible = ids[cover[sat, ids] & (queue[ids] > 0)]
                if len(eligible):
                    capacity = bandwidth_time * np.log1p(cfg.power_max_w * gains[sat, c, eligible] / noise)
                    data = np.minimum(queue[eligible], capacity) + credit[eligible]
                    available.append((float(np.sort(data)[-cfg.subcarriers:].sum()), int(c)))
            short_cells = [c for _, c in sorted(available, reverse=True)[:3]]
            # Idle or low-delivery beams are candidates for a change.
            weak = sorted(range(cfg.beams), key=lambda b: score[1][
                terminals_by_cell[best.beam[0, sat, b]]].sum() if best.beam[0, sat, b] >= 0 else 0.)[:2]
            for beam in weak:
                moves.extend((sat, beam, cell) for cell in short_cells)

        # 先试逐束调整，再从选出的调整中试两束联动。同频干扰可能让两束一起改更有利。
        ranked = []
        picked, picked_score = best, score
        for move in moves:
            candidate = replace_beams((move,))
            result = evaluate(candidate)
            ranked.append((result[0], move))
            if improves(result, picked_score):
                picked, picked_score = candidate, result
        # Keep the top single move per beam before trying pairs; a pair can
        # be accepted even if neither of its isolated moves raised J.
        shortlisted = {}
        for _, move in sorted(ranked, reverse=True):
            shortlisted.setdefault(move[:2], move)
        for first, second in combinations(shortlisted.values(), 2):
            if first[2] == second[2]:
                continue
            candidate = replace_beams((first, second))
            result = evaluate(candidate)
            if improves(result, picked_score):
                picked, picked_score = candidate, result
        best, score = picked, picked_score

        candidate = best.copy()
        allocate(candidate, np.arange(cfg.satellites * cfg.beams - 1, -1, -1))
        candidate.user[0], candidate.power[0], _ = exchange_tones(candidate.user[0], candidate.power[0],
            candidate.beam[0], gains, queue, noise, bandwidth_time, credit, cfg.power_max_w * factors, 1, True)
        # 整个调度用物理模型复核。如果精修的净收益更高，就执行该候选。
        verified = evaluate(candidate)
        return candidate if improves(verified, score) else best

    def refine_power(self, scene, state, slot, best):
        cfg = scene.cfg
        params = physical_args(scene)
        noise, gains, queue = params[7], scene.gains[slot], state.queue
        bandwidth_time = cfg.dt * cfg.subcarrier_bw_hz / np.log(2.)
        zero = np.zeros(cfg.users)

        # 用共同的物理执行核，在状态副本上复算净收益和停传标记。
        def evaluate(candidate):
            result = execute_slot(scene, state.copy(), slot, candidate, arrivals=zero)
            assert not result[14], 'Feasibility repair after power refinement'
            return float(result[0].sum() - result[13]), result[11]

        def optimize(candidate):
            candidate.power[0] = optimize_powers(candidate.user[0], candidate.power[0], candidate.beam[0],
                gains, queue, noise, bandwidth_time, cfg.power_max_w, self.options.power_sweeps)

        # 以当前方案为比较基线。在固定分配下，精修功率后要求当隙停传标记一致。
        incumbent, stops = evaluate(best)
        candidate = best.copy()
        optimize(candidate)
        score, refined_stops = evaluate(candidate)
        if score < incumbent - 1e-4 or not np.array_equal(stops, refined_stops):
            raise AssertionError('Power refinement disagrees with the full physical calculation')
        if score > incumbent + 1e-5:
            best, incumbent = candidate, score

        # 交替版本再试终端分配及子载波调整，然后对新分配再做一次连续功率精修。
        candidate = best.copy()
        members = np.full((cfg.cells, cfg.users_per_cell), -1, np.int32)
        for cell, ids in enumerate(members_for(scene)):
            members[cell, :len(ids)] = ids
        credit = cfg.dt * cfg.lambda0_bps * cfg.rho ** slot * params[10]
        factors = np.arange(1, 9) / 8.
        order = np.arange(cfg.satellites * cfg.beams - 1, -1, -1)
        candidate.user[0], candidate.power[0] = scan_resources(candidate.user[0], candidate.power[0],
            candidate.beam[0], members, scene.cover[slot], gains, queue, noise, bandwidth_time,
            cfg.power_max_w, factors, credit, zero, order)
        candidate.user[0], candidate.power[0], _ = exchange_tones(candidate.user[0], candidate.power[0],
            candidate.beam[0], gains, queue, noise, bandwidth_time, credit, cfg.power_max_w * factors, 1, True)
        optimize(candidate)
        score, _ = evaluate(candidate)
        # 最终用本隙实际净收益比较，只有新方案得分更高才替换。
        if score > incumbent + 1e-5:
            best = candidate
        return best
