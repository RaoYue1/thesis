"""PPO 推理：把当前状态转换成神经网络输入，再生成调度初案。"""
from dataclasses import dataclass

import numpy as np
import torch
from numba import njit
from torch import nn

from .models import empty_chromosome
from .physics import execute_slot, physical_args

@dataclass(frozen=True)
class Caps:
    """权重所能接收的最大输入尺寸，从检查点读取。"""

    satellites: int
    cells: int
    beams: int
    tones: int
    users_per_cell: int

    @property
    def user_dim(self):
        return 6 + 3 * self.satellites
    @property
    def cell_dim(self):
        return 5 * self.satellites + 5
    @property
    def obs_dim(self):
        return self.cells * self.users_per_cell * self.user_dim + self.cells * self.cell_dim + 10


def observe(scene, state, slot, caps, remaining):
    """打包终端、小区和全局三组特征，列顺序与已训练权重一致。"""
    cfg = scene.cfg
    user_features = np.zeros((caps.cells, caps.users_per_cell, caps.user_dim), np.float32)
    cell_features = np.zeros((caps.cells, caps.cell_dim), np.float32)
    positions = scene.terminals_ecef
    positions = (positions - positions.mean(axis=0)) / 1e5
    for cell, members in enumerate(members_for(scene)):
        count = len(members)
        queues = state.queue[members]
        user_features[cell, :count, 0] = np.log1p(queues / 1e4)
        user_features[cell, :count, 1] = queues > 0
        user_features[cell, :count, 2:5] = positions[members]
        for satellite in range(cfg.satellites):
            user_features[cell, :count, 5 + satellite] = np.log1p(scene.gains[slot, satellite, cell, members] * 1e15) / 10
            user_features[cell, :count, 5 + caps.satellites + satellite] = scene.cover[slot, satellite, members]
        # 当前小区内的终端序号写在业务量特征之前。
        user_features[cell, :count, caps.user_dim - caps.satellites - 1] = np.arange(count) / max(1, caps.users_per_cell - 1)

        satellites = range(caps.satellites)
        features = [float(state.association[cell] == s) for s in satellites]
        features.extend(float(state.target[cell] == s) for s in satellites)
        features.extend((max(0, state.finish[cell] - slot) / cfg.slots,
                         max(0, state.next_start_after[cell] - slot) / cfg.slots))
        for array, scale in ((remaining, cfg.slots), (scene.eligible, 1), (scene.available, 1)):
            features.extend(float(array[slot, s, cell]) / scale if s < cfg.satellites else 0 for s in satellites)
        features.extend((np.log1p(queues.sum() / 1e4), np.mean(queues > 0), cell / max(1, caps.cells - 1)))
        cell_features[cell] = features
    # 这些除数是训练时使用的归一化尺度。配置变化后仍使用相同尺度。
    global_state = np.array([slot / cfg.slots, (cfg.slots - slot) / cfg.slots, cfg.power_max_w / .2,
                             cfg.arrival_rate_bps / 5000, cfg.lambda0_bps / 5000, cfg.rho,
                             cfg.subcarriers / 8, cfg.beams / 6, cfg.cells / 28, cfg.users_per_cell / 10], np.float32)
    return dict(users=user_features, cells=cell_features, global_state=global_state)


def members_for(scene):
    # 缓存各小区的终端编号，供同一场景下的后续时隙复用。
    if not hasattr(scene, '_ppo_members'):
        scene._ppo_members = tuple(np.flatnonzero(scene.cell_of == cell) for cell in range(scene.cfg.cells))
    return scene._ppo_members


def masked_choice(logits, mask):
    # 屏蔽不可行动作后选分数最高的一项。并列时取编号靠前的动作。
    ids = np.flatnonzero(mask)
    if not len(ids):
        raise ValueError('No feasible categorical action')
    return int(ids[np.argmax(logits[ids])])


def observe_payload(scene, state, slot, caps, remaining):
    """Append the queue-capped, interference-free offer per terminal/satellite."""
    observation = observe(scene, state, slot, caps, remaining)
    users = observation['users']
    base_dim = caps.user_dim - caps.satellites
    cfg = scene.cfg
    noise = physical_args(scene)[7]
    for cell, members in enumerate(members_for(scene)):
        gain = scene.gains[slot, :cfg.satellites, cell, :][:, members]
        capacity = cfg.dt * cfg.subcarrier_bw_hz * np.log2(1 + cfg.power_max_w * gain / noise)
        offered = np.minimum(state.queue[members], capacity) * scene.cover[slot][:, members]
        users[cell, :len(members), base_dim:base_dim + cfg.satellites] = np.log1p(offered.T / 1e4)
    return observation


@njit(cache=True)
def candidate_terms(gains, queue, noise, bandwidth_time, power, stop_credit, satellite, cell, user,
                    previous_satellites, previous_cells, previous_users, denominators, count):
    """Actual bit changes if the prefix is held fixed and one link is added."""
    denominator = noise
    loss = 0.0
    for i in range(count):
        s, c, u = previous_satellites[i], previous_cells[i], previous_users[i]
        denominator += power * gains[satellite, cell, u]
        signal = power * gains[s, c, u]
        before = min(queue[u], bandwidth_time * np.log2(1 + signal / denominators[i]))
        after = min(queue[u], bandwidth_time * np.log2(1 + signal / (denominators[i] + power * gains[s, c, user])))
        loss += before - after
    delivered = min(queue[user], bandwidth_time * np.log2(1 + power * gains[satellite, cell, user] / denominator))
    return delivered + (stop_credit[user] if delivered > 0 else 0.0), loss, denominator


@njit(cache=True)
def assign_users(base_logits, weights, actual_beams, actual_tones, members, cover, gains, queue,
                 noise, bandwidth_time, power, stop_credit, uniforms, deterministic):
    satellites, beams, tones, choices = base_logits.shape
    users = np.zeros((satellites, beams, tones), np.int64)
    mask = np.zeros((satellites, beams, tones, choices), np.bool_)
    features = np.zeros((satellites, beams, tones, choices, 2), np.float32)
    assigned = np.full((satellites, actual_beams, actual_tones), -1, np.int32)
    seen = np.zeros(len(queue), np.bool_)
    prev_s = np.empty((actual_tones, satellites * actual_beams), np.int32)
    prev_c = np.empty_like(prev_s)
    prev_u = np.empty_like(prev_s)
    denominators = np.empty(prev_s.shape, np.float64)
    counts = np.zeros(actual_tones, np.int32)
    mask[:, :, :, 0] = True
    for s in range(satellites):
        for b in range(actual_beams):
            c = members[s, b, 0]
            if c < 0:
                continue
            for f in range(actual_tones):
                count = counts[f]
                scores = np.full(choices, -np.inf, np.float64)
                scores[0] = base_logits[s, b, f, 0]
                for j in range(1, choices):
                    u = members[s, b, j]
                    if u < 0 or seen[u] or queue[u] <= 0 or not cover[s, u]:
                        continue
                    mask[s, b, f, j] = True
                    gain, loss, _ = candidate_terms(gains, queue, noise, bandwidth_time, power, stop_credit,
                                                    s, c, u, prev_s[f], prev_c[f], prev_u[f], denominators[f], count)
                    features[s, b, f, j, 0] = gain / 1e5
                    features[s, b, f, j, 1] = loss / 1e5
                    scores[j] = (base_logits[s, b, f, j] + weights[0] * features[s, b, f, j, 0]
                                 + weights[1] * features[s, b, f, j, 1])
                if deterministic:
                    choice = np.argmax(scores)
                else:
                    probs = np.exp(scores - np.max(scores))
                    threshold = uniforms[s, b, f] * probs.sum()
                    choice, total = np.argmax(scores), 0.0
                    for j in range(choices):
                        total += probs[j]
                        if total > threshold:
                            choice = j
                            break
                users[s, b, f] = choice
                if choice == 0:
                    continue
                u = members[s, b, choice]
                seen[u] = True
                assigned[s, b, f] = u
                incoming = noise
                for i in range(count):
                    incoming += power * gains[s, c, prev_u[f, i]]
                    denominators[f, i] += power * gains[prev_s[f, i], prev_c[f, i], u]
                prev_s[f, count], prev_c[f, count], prev_u[f, count] = s, c, u
                denominators[f, count] = incoming
                counts[f] += 1
    return assigned, users, mask, features


def choose_cells(scene, state, slot, caps, logits):
    """Existing coverage, handover and beam constraints for the first two decisions."""
    cfg = scene.cfg
    members = members_for(scene)
    zero = np.zeros(cfg.users)
    plan = empty_chromosome(cfg, 1)
    effective = state.copy()
    execute_slot(scene, effective, slot, plan, arrivals=zero)
    switch = np.zeros(caps.cells, np.int64)
    switch_mask = np.zeros((caps.cells, caps.satellites + 1), bool)
    switch_mask[:, 0] = True
    for cell, terminals in enumerate(members):
        if effective.target[cell] < 0 and slot >= effective.next_start_after[cell] and np.any(state.queue[terminals] > 0):
            for s in range(cfg.satellites):
                switch_mask[cell, s + 1] = (s != effective.association[cell] and scene.eligible[slot, s, cell]
                    and slot + cfg.ho_slots < cfg.slots and scene.available[slot:slot + cfg.ho_slots + 1, s, cell].all())
        switch[cell] = masked_choice(logits['switch'][cell], switch_mask[cell])
    plan.h[0] = switch[:cfg.cells] - 1
    shadow = state.copy()
    execute_slot(scene, shadow, slot, plan, arrivals=zero)

    beam = np.zeros((caps.satellites, caps.beams), np.int64)
    beam_mask = np.zeros((*beam.shape, caps.cells + 1), bool)
    beam_mask[..., 0] = True
    used = np.zeros(cfg.cells, bool)
    for s in range(cfg.satellites):
        can_serve = np.array([np.any((state.queue[u] > 0) & scene.cover[slot, s, u]) for u in members])
        allowed = (shadow.association == s) & scene.available[slot, s] & can_serve
        for b in range(cfg.beams):
            beam_mask[s, b, 1:cfg.cells + 1] = allowed & ~used
            beam[s, b] = masked_choice(logits['beam'][s, b], beam_mask[s, b])
            cell = beam[s, b] - 1
            plan.beam[0, s, b] = cell
            if cell >= 0:
                used[cell] = True
    return plan, beam


# PPO 的连续停传设置。age 表示某个终端在本隙之前已经连续停传了多少隙。
@dataclass(frozen=True)
class ContinuityProfile:
    event_bits: float
    excess_bits: float
    beam_weight: float
    grace_slots: int = 2
    age_cap: int = 8

    def pressure(self, age):
        return np.clip(age - self.grace_slots + 1, 0, self.age_cap)

    def charges(self, age):
        return self.event_bits + self.excess_bits * self.pressure(age)


class Actor(nn.Module):
    """与冻结权重匹配的动作网络。"""

    def __init__(self, caps):
        super().__init__()
        self.caps = caps
        self.emb = embedding = 32
        self.backbone = nn.Sequential(nn.Linear(caps.obs_dim, 256), nn.LayerNorm(256), nn.ReLU(),
                                      nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU())
        self.user_encoder = nn.Sequential(nn.Linear(caps.user_dim, embedding), nn.ReLU(), nn.Linear(embedding, embedding))
        self.cell_encoder = nn.Sequential(nn.Linear(caps.cell_dim + embedding, embedding), nn.ReLU(),
                                          nn.Linear(embedding, embedding))
        self.switch_head = nn.Linear(256 + embedding, caps.satellites + 1)
        self.beam_query = nn.Linear(256, caps.satellites * caps.beams * embedding)
        self.beam_idle = nn.Linear(256, caps.satellites * caps.beams)
        self.user_query = nn.Linear(256, caps.satellites * caps.tones * embedding)
        self.user_idle = nn.Linear(256, caps.satellites * caps.beams * caps.tones)
        self.interference_weights = nn.Parameter(torch.zeros(2))

    def encode(self, obs):
        """同时计算小区切换和波束指向的候选分数。"""
        users, cells = obs['users'], obs['cells']
        caps, count = self.caps, len(users)
        flat = torch.cat((users.flatten(1), cells.flatten(1), obs['global_state']), dim=-1)
        hidden = self.backbone(flat)
        user_vectors = self.user_encoder(users)
        cell_vectors = self.cell_encoder(torch.cat((cells, user_vectors.mean(dim=2)), dim=-1))
        switch = self.switch_head(torch.cat((hidden[:, None].expand(-1, caps.cells, -1), cell_vectors), dim=-1))
        query = self.beam_query(hidden).reshape(count, caps.satellites, caps.beams, self.emb)
        scores = torch.einsum('nsbe,nce->nsbc', query, cell_vectors) / self.emb**.5
        idle = self.beam_idle(hidden).reshape(count, caps.satellites, caps.beams, 1)
        return dict(hidden=hidden, users=user_vectors, switch=switch, beam=torch.cat((idle, scores), dim=-1))

    def conditional(self, encoded, beam):
        """根据已选波束指向，给其中的终端计算子载波分配分数。"""
        caps, hidden = self.caps, encoded['hidden']
        count = len(hidden)
        cell_ids = (beam - 1).clamp_min(0)
        batch = torch.arange(count)[:, None, None]
        chosen = encoded['users'][batch, cell_ids]  # 批次、卫星、波束、终端、特征
        query = self.user_query(hidden).reshape(count, caps.satellites, caps.tones, self.emb)
        scores = torch.einsum('nsfe,nsbue->nsbfu', query, chosen) / self.emb**.5
        idle = self.user_idle(hidden).reshape(count, caps.satellites, caps.beams, caps.tones, 1)
        return torch.cat((idle, scores), dim=-1)


class PpoPolicy:
    """已训练模型在仿真中固定，按当前观测为一个时隙给出初案。"""

    def __init__(self, caps, profile, actor):
        self.caps = caps
        self.profile = profile
        self.actor = actor

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        caps = Caps(**checkpoint['caps'])
        actor = Actor(caps)
        actor.load_state_dict(checkpoint["actor"])
        return cls(caps, ContinuityProfile(**checkpoint["profile"]), actor.eval())

    @torch.no_grad()
    def propose(self, scene, state, k, age, remaining):
        cfg = scene.cfg
        # 把当前队列、覆盖和业务信息整理成神经网络可读的输入。
        obs = observe_payload(scene, state, k, self.caps, remaining)
        batch = {name: torch.as_tensor(value)[None] for name, value in obs.items()}
        encoded = self.actor.encode(batch)
        cell_members = members_for(scene)
        # 给等待较久且仍有数据的终端增加服务倾向。
        pressure = self.profile.pressure(age) * (state.queue > 0)
        beam_bias = np.zeros((self.caps.satellites, self.caps.cells + 1), np.float32)
        for s in range(cfg.satellites):
            covered = pressure * scene.cover[k, s]
            for cell, terminals in enumerate(cell_members):
                beam_bias[s, cell + 1] = self.profile.beam_weight * covered[terminals].mean() / 4
        encoded['beam'] = encoded['beam'] + torch.as_tensor(beam_bias)[None, :, None, :]
        logits = {name: encoded[name][0].numpy() for name in ('switch', 'beam')}
        # 先决定切换和每束服务哪个小区，再根据选中的小区挑终端。
        plan, beam = choose_cells(scene, state, k, self.caps, logits)
        base = self.actor.conditional(encoded, torch.as_tensor(beam)[None])
        members = np.full((self.caps.satellites, self.caps.beams, self.caps.users_per_cell + 1), -1, np.int32)
        for s, b in np.argwhere(plan.beam[0] >= 0):
            cell = plan.beam[0, s, b]
            terminals = cell_members[cell]
            members[s, b, 0] = cell
            members[s, b, 1:len(terminals) + 1] = terminals
        args = physical_args(scene)
        # 终端选择时同时考虑常规停传代价和连续等待代价。
        credit = cfg.dt * cfg.lambda0_bps * cfg.rho ** k * args[10] + self.profile.charges(age)
        uniforms = np.zeros(base.shape[1:-1])
        assigned, _, _, _ = assign_users(base[0].numpy(), self.actor.interference_weights.numpy(), cfg.beams,
            cfg.subcarriers, members, scene.cover[k], scene.gains[k], state.queue, args[7],
            cfg.dt * cfg.subcarrier_bw_hz, cfg.power_max_w, credit, uniforms, True)
        plan.user[0] = assigned[:cfg.satellites]
        # PPO 初案给激活终端满功率。功率的离散搜索和连续精修在后面进行。
        plan.power[0] = cfg.power_max_w * (plan.user[0] >= 0)
        return plan
