"""PPO 搜索使用的数值计算：分配资源、联合换频、连续功率。"""
import numpy as np
from numba import njit

@njit(cache=True)
def marginal(user, power, satellite, cell, gains, queue, noise, bandwidth_time, credit, guard,
             other_users, other_powers, other_sat, other_cell, before, signals, denominators, count):
    if user < 0:
        return 0., 0.
    incoming = noise
    loss = 0.
    for i in range(count):
        incoming += other_powers[i] * gains[satellite, cell, other_users[i]]
        after = min(queue[other_users[i]], bandwidth_time * np.log1p(signals[i] / (
            denominators[i] + power * gains[other_sat[i], other_cell[i], user])))
        loss += before[i] - after
    own = min(queue[user], bandwidth_time * np.log1p(power * gains[satellite, cell, user] / incoming))
    if own <= 0.:
        return own - loss, own - loss
    raw = own - loss + credit[user]
    return raw, raw + guard[user]


@njit(cache=True)
def scan_resources(users, powers, beams, members, cover, gains, queue, noise, bandwidth_time,
                   pmax, factors, credit, guard, beam_order):
    satellites, count_beams, tones = users.shape
    users, powers = users.copy(), powers.copy()
    used = np.zeros(len(queue), np.bool_)
    size = satellites * count_beams
    other_users = np.empty(size, np.int32)
    other_sat = np.empty(size, np.int32)
    other_cell = np.empty(size, np.int32)
    other_powers = np.empty(size)
    denominators = np.empty(size)
    signals = np.empty(size)
    before = np.empty(size)
    for s, b, f in np.ndindex(users.shape):
        if users[s, b, f] >= 0:
            used[users[s, b, f]] = True
    for step in beam_order:
        s, b = step // count_beams, step % count_beams
        cell = beams[s, b]
        if cell < 0:
            continue
        for f in range(tones):
            incumbent = users[s, b, f]
            power = powers[s, b, f]
            if incumbent >= 0:
                used[incumbent] = False
            count = 0
            for ss in range(satellites):
                for bb in range(count_beams):
                    u = users[ss, bb, f]
                    if u >= 0 and (ss != s or bb != b):
                        other_users[count] = u
                        other_sat[count] = ss
                        other_cell[count] = beams[ss, bb]
                        other_powers[count] = powers[ss, bb, f]
                        count += 1
            for i in range(count):
                ss, cc, u = other_sat[i], other_cell[i], other_users[i]
                denom = noise
                for j in range(count):
                    if i != j:
                        denom += other_powers[j] * gains[ss, cc, other_users[j]]
                denominators[i] = denom
                signals[i] = other_powers[i] * gains[ss, cc, u]
                before[i] = min(queue[u], bandwidth_time * np.log1p(signals[i] / denom))
            raw, augmented = marginal(incumbent, power, s, cell, gains, queue, noise, bandwidth_time, credit,
                guard, other_users, other_powers, other_sat, other_cell, before, signals, denominators, count)
            winner, winner_power, best = incumbent, power, augmented
            if raw < -1e-6 and augmented < -1e-6:
                winner, winner_power, best = -1, 0., 0.
            for u in members[cell]:
                if u < 0 or used[u] or not cover[s, u] or queue[u] <= 0:
                    continue
                for ratio in factors:
                    candidate_power = pmax * ratio
                    if u == incumbent and candidate_power == power:
                        continue
                    new_raw, candidate = marginal(u, candidate_power, s, cell, gains, queue, noise, bandwidth_time,
                        credit, guard, other_users, other_powers, other_sat, other_cell, before, signals, denominators, count)
                    if new_raw > raw + 1e-6 and candidate > best + 1e-6:
                        winner, winner_power, best = u, candidate_power, candidate
            users[s, b, f], powers[s, b, f] = winner, winner_power
            if winner >= 0:
                used[winner] = True
    return users, powers


@njit(cache=True)
def best_assignment(scores):
    """Hungarian maximum-weight matching: each source goes to one destination."""
    n = len(scores)
    row_dual = np.zeros(n + 1)
    column_dual = np.zeros(n + 1)
    owner = np.zeros(n + 1, np.int32)
    parent = np.zeros(n + 1, np.int32)
    for row in range(1, n + 1):
        owner[0] = row
        current = 0
        distance = np.full(n + 1, np.inf)
        marked = np.zeros(n + 1, np.bool_)
        while True:
            marked[current] = True
            active = owner[current]
            delta = np.inf
            next_column = 0
            for col in range(1, n + 1):
                if not marked[col]:
                    reduced = -scores[active - 1, col - 1] - row_dual[active] - column_dual[col]
                    if reduced < distance[col]:
                        distance[col], parent[col] = reduced, current
                    if distance[col] < delta:
                        delta, next_column = distance[col], col
            for col in range(n + 1):
                if marked[col]:
                    row_dual[owner[col]] += delta
                    column_dual[col] -= delta
                else:
                    distance[col] -= delta
            current = next_column
            if owner[current] == 0:
                break
        while current:
            previous = parent[current]
            owner[current] = owner[previous]
            current = previous
    assignment = np.empty(n, np.int32)
    for col in range(1, n + 1):
        assignment[owner[col] - 1] = col - 1
    return assignment


@njit(cache=True)
def exchange_tones(users, powers, beams, gains, queue, noise, bandwidth_time, credit, levels, passes, joint_assignment):
    """Greedily accept disjoint positive exchanges in each fixed beam per pass."""
    users, powers = users.copy(), powers.copy()
    satellites, beam_count, tones = users.shape
    max_links = satellites * beam_count
    other_users = np.empty(max_links, np.int32)
    other_satellites = np.empty(max_links, np.int32)
    other_cells = np.empty(max_links, np.int32)
    other_powers = np.empty(max_links)
    before = np.empty(max_links)
    signals = np.empty(max_links)
    denominators = np.empty(max_links)
    scores = np.empty((tones, tones))
    chosen_powers = np.empty_like(scores)
    zero_guard = np.zeros(len(queue))
    count_moves = 0
    for sweep in range(passes):
        moves_at_start = count_moves
        for position in range(max_links):
            beam_id = position if sweep % 2 == 0 else max_links - position - 1
            s, b = beam_id // beam_count, beam_id % beam_count
            c = beams[s, b]
            if c < 0 or not np.any(users[s, b] >= 0):
                continue
            for f in range(tones):
                count = 0
                for ss in range(satellites):
                    for bb in range(beam_count):
                        u = users[ss, bb, f]
                        if u >= 0 and (ss != s or bb != b):
                            other_users[count] = u
                            other_satellites[count] = ss
                            other_cells[count] = beams[ss, bb]
                            other_powers[count] = powers[ss, bb, f]
                            count += 1
                for i in range(count):
                    ss, cc, u = other_satellites[i], other_cells[i], other_users[i]
                    d = noise
                    for j in range(count):
                        if i != j:
                            d += other_powers[j] * gains[ss, cc, other_users[j]]
                    denominators[i] = d
                    signals[i] = other_powers[i] * gains[ss, cc, u]
                    before[i] = min(queue[u], bandwidth_time * np.log1p(signals[i] / d))
                for g in range(tones):
                    u, p = users[s, b, g], powers[s, b, g]
                    best, _ = marginal(u, p, s, c, gains, queue, noise, bandwidth_time, credit, zero_guard,
                        other_users, other_powers, other_satellites, other_cells, before, signals, denominators, count)
                    if f != g and u >= 0:
                        for level in levels:
                            if level == powers[s, b, g]:
                                continue
                            value, _ = marginal(u, level, s, c, gains, queue, noise, bandwidth_time, credit, zero_guard,
                                other_users, other_powers, other_satellites, other_cells, before, signals, denominators, count)
                            if value > best:
                                best, p = value, level
                    scores[f, g], chosen_powers[f, g] = best, p
            if joint_assignment:
                assignment = best_assignment(scores)
                gain = 0.
                for f in range(tones):
                    gain += scores[f, assignment[f]] - scores[f, f]
                if gain > 1e-5:
                    old_users = users[s, b].copy()
                    for f in range(tones):
                        users[s, b, f] = old_users[assignment[f]]
                        powers[s, b, f] = chosen_powers[f, assignment[f]]
                        if users[s, b, f] != old_users[f]:
                            count_moves += 1
                continue
            available = np.ones(tones, np.bool_)
            # Once two tones move, the other tones' entries remain exact because
            # both the interference and current-slot objective separate by tone.
            for _ in range(tones // 2):
                left, right = -1, -1
                best_gain = 1e-5
                for f in range(tones):
                    if not available[f]:
                        continue
                    for g in range(f + 1, tones):
                        if not available[g] or users[s, b, f] == users[s, b, g]:
                            continue
                        delta = scores[f, g] + scores[g, f] - scores[f, f] - scores[g, g]
                        if delta > best_gain:
                            left, right, best_gain = f, g, delta
                if left < 0:
                    break
                user_left, user_right = users[s, b, left], users[s, b, right]
                users[s, b, left], users[s, b, right] = user_right, user_left
                powers[s, b, left] = chosen_powers[left, right]
                powers[s, b, right] = chosen_powers[right, left]
                available[left] = available[right] = False
                count_moves += 2
        if moves_at_start == count_moves:
            break
    return users, powers, count_moves


@njit(cache=True)
# 保持其余链路不动，试给第 index 条链路一个新功率，算这个频率合计能发多少数据。
def _bits_at_power(power, index, link_count, signals, interference, channel, backlog, bandwidth_time):
    total = 0.
    for receiver in range(link_count):
        # 对自己的接收端，新功率改的是有效信号。对其他接收端，新功率改的是干扰。
        if receiver == index:
            signal = channel[receiver, index] * power
            denominator = interference[receiver]
        else:
            signal = signals[receiver]
            denominator = interference[receiver] + channel[receiver, index] * power
        # 只有队列里真实有的数据才计入收益。信道容量再大也至多传清当前积压。
        total += min(backlog[receiver], bandwidth_time * np.log1p(signal / denominator))
    return total


@njit(cache=True)
# 波束和终端分配已定。按子载波分别优化功率，每次只动一条链路。
def optimize_powers(users, powers, beams, gains, queue, noise, bandwidth_time, pmax, sweeps):
    """Coordinate search with queue-saturation breakpoints and bounded scalar refinement."""
    powers = powers.copy()
    satellites, beam_count, tones = users.shape
    maximum_links = satellites * beam_count
    link_s = np.empty(maximum_links, np.int32)
    link_b = np.empty_like(link_s)
    link_u = np.empty_like(link_s)
    link_power = np.empty(maximum_links)
    backlog = np.empty(maximum_links)
    channel = np.empty((maximum_links, maximum_links))
    signals = np.empty(maximum_links)
    interference = np.empty(maximum_links)
    working_denominator = np.empty(maximum_links)
    # Preserve the previous scheduler's smallest active level. A silent link
    # remains a separate scheduling decision rather than a tiny positive power.
    # 活跃链路在 Pmax/8 到 Pmax 之间取实数。0 W 由调度决定，表示关闭。
    pmin = pmax / 8.
    anchors = np.empty(9 + maximum_links)
    gamma = np.empty(maximum_links)
    # 把所有用同一个子载波的链路收集起来，因为这些链路会相互干扰。
    for tone in range(tones):
        n = 0
        for s in range(satellites):
            for b in range(beam_count):
                u = users[s, b, tone]
                if u >= 0:
                    link_s[n], link_b[n], link_u[n] = s, b, u
                    link_power[n], backlog[n] = powers[s, b, tone], queue[u]
                    gamma[n] = np.expm1(min(700., queue[u] / bandwidth_time))
                    n += 1
        if n == 0:
            continue
        for i in range(n):
            s, b = link_s[i], link_b[i]
            cell = beams[s, b]
            denom = noise
            for j in range(n):
                # 矩阵第 i 行第 j 列表示终端 j 到接收波束 i 的链路增益。
                channel[i, j] = gains[s, cell, link_u[j]]
                if i != j:
                    denom += channel[i, j] * link_power[j]
            interference[i] = denom
            signals[i] = link_power[i] * channel[i, i]
        # 每遍依次尝试各条链路。后一遍反着扫，让开头和末尾的链路都获得靠前调整的机会。
        for sweep in range(sweeps):
            changed = False
            for step in range(n):
                index = step if sweep % 2 == 0 else n - step - 1
                old = link_power[index]
                for i in range(n):
                    working_denominator[i] = (interference[i] if i == index else
                        max(noise, interference[i] - channel[i, index] * old))
                # 先试原八档和当前功率，再把能让自己或邻居刚好传清积压的功率加入候选点。
                count = 9
                for a in range(8):
                    anchors[a] = pmax * (a + 1) / 8.
                anchors[8] = old
                for i in range(n):
                    coupling = channel[i, index]
                    if coupling <= 0. or gamma[i] <= 0.:
                        continue
                    if i == index:
                        threshold = gamma[i] * working_denominator[i] / coupling
                    else:
                        threshold = (signals[i] / gamma[i] - working_denominator[i]) / coupling
                    if pmin < threshold < pmax:
                        anchors[count] = threshold
                        count += 1

                def evaluate(power):
                    return _bits_at_power(power, index, n, signals, working_denominator,
                                          channel, backlog, bandwidth_time)

                baseline = evaluate(old)
                best_power, best = old, baseline
                for a in range(count):
                    point = anchors[a]
                    value = evaluate(point)
                    if value > best + 1e-6:
                        best_power, best = point, value

                # Golden-section trials inside the two adjacent sampled gaps.
                # Keep the incumbent and all endpoint trials for nonunimodal cases.
                # 在最佳采样点左右的相邻区间再试实数功率。代码用黄金分割缩小区间。
                lower, upper = pmin, pmax
                anchor = best_power
                for a in range(count):
                    point = anchors[a]
                    if point < anchor:
                        lower = max(lower, point)
                    elif point > anchor:
                        upper = min(upper, point)
                for side in range(2):
                    left, right = (lower, anchor) if side == 0 else (anchor, upper)
                    if right - left <= 1e-7 * pmax:
                        continue
                    a = right - .6180339887498949 * (right - left)
                    b = left + .6180339887498949 * (right - left)
                    fa, fb = evaluate(a), evaluate(b)
                    for _ in range(9):
                        if fa < fb:
                            left, a, fa = a, b, fb
                            b = left + .6180339887498949 * (right - left)
                            fb = evaluate(b)
                        else:
                            right, b, fb = b, a, fa
                            a = right - .6180339887498949 * (right - left)
                            fa = evaluate(a)
                    trial, value = (a, fa) if fa > fb else (b, fb)
                    if value > best + 1e-6:
                        best_power, best = trial, value

                # 只接受提高同频有效总传输的修改，然后更新这条链路对其他链路的干扰。
                if best > baseline + 1e-5:
                    link_power[index] = best_power
                    signals[index] = best_power * channel[index, index]
                    for i in range(n):
                        if i != index:
                            interference[i] = working_denominator[i] + channel[i, index] * best_power
                    changed = True
            if not changed:
                break
        for i in range(n):
            powers[link_s[i], link_b[i], tone] = link_power[i]
    return powers
