# 数据容器：保存实际系统状态、候选调度方案和仿真结果。
"""Explicit physical state and compact, lossless mixed chromosome containers."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# 已执行的真实状态；候选方案评价时必须复制，不能直接改它。
@dataclass
class State:
    queue: np.ndarray  # 每终端当前积压，单位 bit
    association: np.ndarray  # 每小区当前有效卫星；-1表示无有效关联
    target: np.ndarray  # 每小区正在接入的目标卫星；-1表示没有切换任务
    finish: np.ndarray  # 当前任务的固定完成时隙；-1表示没有任务
    next_start_after: np.ndarray  # C2b允许再次启动的最早时隙，不是额外等待时长

    # 复制数组，避免候选之间或候选与实际状态互相影响。
    def copy(self):
        return State(*(x.copy() for x in self.__dict__.values()))


# 一份剩余窗口内的候选方案，联合编码切换和通信资源。
@dataclass
class Chromosome:
    # h[t,c]=s means h_cs(t)=1; -1 means all h_cs(t)=0.
    # This representation enforces at most one proposed target per cell/slot.
    h: np.ndarray  # 形状[剩余时隙,小区]；目标卫星编号，-1表示不启动
    beam: np.ndarray  # 形状[剩余时隙,卫星,波束]；目标小区编号，-1为空闲
    user: np.ndarray  # 形状[剩余时隙,卫星,波束,子载波]；终端编号，-1为空闲
    power: np.ndarray  # 与user同形状的候选发射功率，单位 W

    # 复制数组，避免候选之间或候选与实际状态互相影响。
    def copy(self):
        return Chromosome(self.h.copy(), self.beam.copy(), self.user.copy(), self.power.copy())

    # 去掉已执行的首隙，供下一轮滚动规划继承。
    def tail(self):
        return Chromosome(self.h[1:].copy(), self.beam[1:].copy(),
                          self.user[1:].copy(), self.power[1:].copy())


# 把统计摘要、完整时序和搜索记录一起返回。
@dataclass
class SimulationResult:
    method: str  # 算法名称
    seed: int  # 场景种子，确定布局和业务到达
    summary: dict  # 累计指标与耗时摘要
    traces: dict  # 完整逐时隙数组
    convergence: list  # 各规划时隙的遗传搜索记录


# 建立全空闲方案：类别量为 -1，发射功率为 0。
def empty_chromosome(cfg, horizon):
    shape = (horizon, cfg.satellites, cfg.beams, cfg.subcarriers)
    return Chromosome(np.full((horizon, cfg.cells), -1, np.int32),
                      np.full(shape[:-1], -1, np.int32),
                      np.full(shape, -1, np.int32), np.zeros(shape, np.float64))


# 初始接入视为已完成：先均衡小区数，平局时选链路较强的卫星。
def initial_state(scene):
    cfg = scene.cfg
    assoc = np.full(cfg.cells, -1, np.int32)
    loads = np.zeros(cfg.satellites, int)
    for c in range(cfg.cells):
        sats = np.flatnonzero(scene.available[0, :, c])
        if len(sats):
            members = np.flatnonzero(scene.cell_of == c)
            s = min(sats, key=lambda j: (loads[j], -float(scene.gains[0, j, c, members].max()), int(j)))
            assoc[c] = s
            loads[s] += 1
    queue = np.full(cfg.users, cfg.initial_queue_bits, np.float64)
    return State(queue, assoc, np.full(cfg.cells, -1, np.int32),
                 np.full(cfg.cells, -1, np.int32), np.zeros(cfg.cells, np.int32))
