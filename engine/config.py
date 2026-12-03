# 参数总表：集中设置场景、链路、业务和遗传算法参数，并检查取值。
"""Validated, JSON-serializable parameters for the satellite uplink experiments.

All distances, durations, powers, rates and queues use SI units. Scenario values
are simulation assumptions rather than parameters claimed by the patent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from typing import Any


# 从 settings.toml 读取场景与 GA 参数。
@dataclass
class Config:
    satellites: int  # 参与调度的同轨卫星数，属于仿真规模设置
    cells: int  # 地面小区数
    users_per_cell: int  # 每小区终端数，总终端数由两者相乘得到
    beams: int  # 每星最多同时点亮的波束数，上限为6
    subcarriers: int  # 每波束的正交子载波数；跨小区允许同频复用
    slots: int  # 观察窗口的时隙数
    dt: float  # 单个时隙长度，单位 s
    altitude_m: float  # 圆轨道高度，单位 m；600000 m 即600 km
    inclination_deg: float  # 轨道倾角，单位度
    phase_spacing_deg: float  # 相邻卫星轨道相位差，单位度
    center_lat_deg: float  # 研究区域中心纬度，单位度；场景位置假设
    center_lon_deg: float  # 研究区域中心经度，单位度；场景位置假设
    cell_spacing_m: float  # 相邻小区中心间距，单位 m
    cell_radius_m: float  # 终端相对小区中心的分布半径，单位 m
    frequency_hz: float  # 载波频率，单位 Hz；当前为2 GHz
    subcarrier_bw_hz: float  # 每个子载波带宽，单位 Hz；总带宽为子载波数乘该值
    power_max_w: float  # 单终端发射功率上限，单位 W
    tx_gain_dbi: float  # 终端发射天线增益，单位 dBi；此处作常数近似
    rx_gain_dbi: float  # 卫星接收波束中心的峰值增益，单位 dBi
    beamwidth_3db_deg: float  # 半功率波束全宽，单位度；当前取值是仿真假设
    max_attenuation_db: float  # 相对波束中心的最大衰减，单位 dB；仿真假设
    gt_dbk: float  # 接收增益与系统噪声温度之比，单位 dB/K，用于计算噪声
    elevation_min_deg: float  # 最低业务仰角，单位度
    scan_max_deg: float  # 波束相对星下方向的最大扫描角，单位度
    extra_loss_db: float  # 额外固定传播损耗，单位 dB；仿真假设
    handover_s: float  # 单次切换的固定附加时延，单位 s；换算成整时隙等待
    packet_bits: float  # 生成业务时使用的数据包长度，单位 bit
    lambda0_bps: float  # 初始停传惩罚系数，单位 bit/s；乘时间后与数据收益同量纲
    rho: float  # 每个实际时隙的惩罚衰减因子，越接近1衰减越慢
    population: int  # 每代保留的候选个体数
    generations: int  # 最大进化代数，另有早停条件
    tournament: int  # 每次锦标赛选取的候选数，从中选择适应度最高者
    elites: int  # 直接保留到下一代的最好个体数
    crossover: float  # 发生交叉操作的概率
    mutation: float  # 资源块变异的基准概率
    stall_generations: int  # 连续缺乏足够改进时，允许等待的代数
    relative_tolerance: float  # 判断搜索改进是否足够大的相对阈值

    # 负载由实验设置换算，其余字段为物理模型的默认行为。
    initial_queue_bits: float = 0.0  # 每终端的初始积压，单位 bit
    arrival_rate_bps: float = 0.0  # 每终端的基准平均到达率，单位 bit/s
    load_multiplier: float = 1.0  # 统一放大或缩小业务到达强度
    traffic: str = "uniform"  # 业务分布：uniform均匀、hotspot热点、bursty突发
    terminal_weights: list[float] | None = None  # 每终端的停传权重；None表示全部为1，权重无量纲

    # 总终端数由小区数与每小区终端数相乘得到。
    @property
    def users(self) -> int:
        return self.cells * self.users_per_cell

    # 等待时隙数向上取整，保证离散等待不短于配置的切换时延。
    @property
    def ho_slots(self) -> int:
        return math.ceil(self.handover_s / self.dt)

    # 尽早拒绝不合法参数，避免运行到一半才发现配置错误。
    def validate(self) -> "Config":
        positive_ints = ("satellites", "cells", "users_per_cell", "beams",
                         "subcarriers", "slots", "population", "generations",
                         "tournament", "stall_generations")
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.elites, bool) or not isinstance(self.elites, int):
            raise ValueError("elites must be an integer")
        if not 0 <= self.elites < self.population:
            raise ValueError("elites must be between 0 and population - 1")
        if self.tournament > self.population:
            raise ValueError("tournament cannot exceed population")
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{item.name} must be finite")
        for name in ("dt", "altitude_m", "cell_spacing_m", "frequency_hz",
                     "subcarrier_bw_hz", "power_max_w", "beamwidth_3db_deg",
                     "packet_bits", "handover_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("cell_radius_m", "initial_queue_bits",
                     "arrival_rate_bps", "lambda0_bps", "load_multiplier",
                     "relative_tolerance", "extra_loss_db"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in ("rho", "crossover", "mutation"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.rho == 0:
            raise ValueError("rho must be positive; rho=1 is available for constant-weight control cases")
        if not -90 <= self.center_lat_deg <= 90:
            raise ValueError("center_lat_deg must be in [-90, 90]")
        if not 0 < self.inclination_deg < 180:
            raise ValueError("inclination_deg must be in (0, 180)")
        maximum_latitude = min(self.inclination_deg, 180 - self.inclination_deg)
        if abs(self.center_lat_deg) > maximum_latitude + 1e-12:
            raise ValueError("the orbit inclination cannot reach the region center")
        if not 0 <= self.elevation_min_deg < 90:
            raise ValueError("elevation_min_deg must be in [0, 90)")
        for name in ("scan_max_deg", "beamwidth_3db_deg"):
            if not 0 < getattr(self, name) < 90:
                raise ValueError(f"{name} must be in (0, 90)")
        if self.traffic not in {"uniform", "hotspot", "bursty"}:
            raise ValueError("traffic must be uniform, hotspot or bursty")
        if self.beams > 6:
            raise ValueError("at most six beams per satellite are supported")
        if self.max_attenuation_db <= 3:
            raise ValueError("max_attenuation_db must exceed 3 dB")
        if self.terminal_weights is not None:
            if not isinstance(self.terminal_weights, list) or len(self.terminal_weights) != self.users:
                raise ValueError("terminal_weights must contain one weight per terminal")
            if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0
                   for w in self.terminal_weights):
                raise ValueError("terminal_weights must be finite and nonnegative")
        return self

    # 转成普通字典，便于保存本次实际使用的完整参数。
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # 只接受已定义的参数名，防止拼写错误被悄悄忽略。
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        unknown = set(data) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
        return cls(**data).validate()
