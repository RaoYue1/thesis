# 场景生成：计算轨道、完整时隙覆盖、链路增益和随机业务到达。
"""Spherical-Earth orbit, continuous coverage, uplink gains and traffic.

The orbit is circular, with the middle satellite over the region center at
t=0 on the ascending arc. Earth rotates under the inertial orbit. Coverage is
computed continuously using conservative interval subdivision with an angular
velocity bound; a slot must be wholly inside a certified coverage interval.
This avoids the false coverage from a midpoint-only visibility test.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from typing import Callable

import numpy as np

from .config import Config

EARTH_RADIUS_M = 6_371_000.0
EARTH_MU = 3.986004418e14
EARTH_ROTATION_RAD_S = 7.2921159e-5
LIGHT_SPEED_M_S = 299_792_458.0
COVERAGE_TIME_TOL_S = 1e-7


# 保存同一场景的外生输入，供不同算法公平共用。
@dataclass
class Scene:
    cfg: Config  # 本场景的完整配置
    seed: int  # 生成场景的随机种子
    centers_ecef: np.ndarray  # 小区中心的地固坐标，形状[小区,3]，单位 m
    terminals_ecef: np.ndarray  # 终端地固坐标，形状[终端,3]，单位 m
    cell_of: np.ndarray  # 每个终端所属的小区编号
    cover: np.ndarray  # 逐终端完整时隙覆盖，形状[时隙,卫星,终端]
    available: np.ndarray  # 逐小区覆盖资格：至少一个终端有完整覆盖
    eligible: np.ndarray  # 切换资格：建立期间及首个业务时隙均满足小区覆盖
    gains: np.ndarray  # 到实际小区指向的链路增益，形状[时隙,卫星,指向小区,终端]
    distances: np.ndarray  # 星地距离，形状[时隙,卫星,终端]，单位 m
    arrivals: np.ndarray  # 时隙末新到达数据，形状[时隙,终端]，单位 bit
    windows: list[dict]  # 逐星逐终端的连续覆盖起止时间，单位 s
    satellite_mid_ecef: np.ndarray  # 时隙中点的卫星地固坐标，形状[时隙,卫星,3]，单位 m


# 只保留向量方向，去掉长度影响。
def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


# 用叉积和点积求夹角，在夹角接近零时也保持稳定。
def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Stable angle including the zero off-axis angle at beam boresight."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                      np.sum(a * b, axis=-1))


# 建立研究区域中心的天顶、正东和正北方向。
def region_basis(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    latitude, longitude = np.deg2rad([cfg.center_lat_deg, cfg.center_lon_deg])
    up = np.array([math.cos(latitude) * math.cos(longitude),
                   math.cos(latitude) * math.sin(longitude), math.sin(latitude)])
    east = np.array([-math.sin(longitude), math.cos(longitude), 0.0])
    north = np.cross(up, east)
    return up, east, north


# 按圆轨道推进卫星位置，再考虑地球自转转到地固坐标。
def satellite_positions(cfg: Config, times: np.ndarray | float) -> np.ndarray:
    """Return ECEF positions, shape ``times.shape + (S, 3)`` in meters."""
    up, east, north = region_basis(cfg)
    sine_heading = np.cos(np.deg2rad(cfg.inclination_deg)) / max(
        np.cos(np.deg2rad(cfg.center_lat_deg)), 1e-15)
    sine_heading = np.clip(sine_heading, -1.0, 1.0)
    tangent = math.sqrt(max(0.0, 1.0 - sine_heading**2)) * north + sine_heading * east
    radius = EARTH_RADIUS_M + cfg.altitude_m
    mean_motion = math.sqrt(EARTH_MU / radius**3)
    times = np.asarray(times, dtype=np.float64)
    phases = (np.arange(cfg.satellites) - (cfg.satellites - 1) / 2) * np.deg2rad(
        cfg.phase_spacing_deg)
    anomaly = times[..., None] * mean_motion + phases
    positions = radius * (np.cos(anomaly)[..., None] * up
                          + np.sin(anomaly)[..., None] * tangent)
    rotation = EARTH_ROTATION_RAD_S * times[..., None]
    c, s = np.cos(rotation), np.sin(rotation)
    x, y = positions[..., 0].copy(), positions[..., 1].copy()
    positions[..., 0] = c * x + s * y
    positions[..., 1] = -s * x + c * y
    return positions


# 把局部平面位置映射到球形地表，避免把地面当成平面。
def _surface_offsets(up: np.ndarray, east: np.ndarray, north: np.ndarray,
                     xy: np.ndarray) -> np.ndarray:
    """Map tangent-plane offsets to the sphere using the exponential map."""
    radius = np.linalg.norm(xy, axis=-1)
    direction = xy[..., 0, None] * east + xy[..., 1, None] * north
    direction = direction / np.maximum(radius[..., None], 1e-30)
    arc = radius / EARTH_RADIUS_M
    return EARTH_RADIUS_M * (np.cos(arc)[..., None] * up
                             + np.sin(arc)[..., None] * direction)


# 布置六边形小区，终端在各小区圆盘内按面积均匀抽样。
def ground_layout(cfg: Config, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact hexagonal cell centers and terminals uniform in surface disks."""
    ring = math.ceil(math.sqrt(cfg.cells)) + 1
    axial = [(q, r) for q in range(-ring, ring + 1) for r in range(-ring, ring + 1)]
    axial.sort(key=lambda qr: (qr[0]**2 + qr[0] * qr[1] + qr[1]**2, qr[1], qr[0]))
    xy = cfg.cell_spacing_m * np.asarray(
        [[q + r / 2, math.sqrt(3) * r / 2] for q, r in axial[:cfg.cells]])
    xy -= xy.mean(axis=0)
    up, east, north = region_basis(cfg)
    centers = _surface_offsets(up, east, north, xy)
    cell_of = np.repeat(np.arange(cfg.cells, dtype=np.int32), cfg.users_per_cell)
    radii = cfg.cell_radius_m * np.sqrt(rng.random(cfg.users))
    angles = rng.uniform(0.0, 2 * np.pi, cfg.users)
    terminals = np.empty((cfg.users, 3), dtype=np.float64)
    for user, cell in enumerate(cell_of):
        cell_up = centers[cell] / EARTH_RADIUS_M
        cell_east = _unit(np.cross(np.array([0.0, 0.0, 1.0]), cell_up))
        cell_north = np.cross(cell_up, cell_east)
        offsets = np.array([[radii[user] * np.cos(angles[user]),
                             radii[user] * np.sin(angles[user])]])
        terminals[user] = _surface_offsets(cell_up, cell_east, cell_north, offsets)[0]
    return centers, terminals, cell_of


# 仰角余量和扫描余量都非负时，当前几何条件才合格。
def coverage_margins(cfg: Config, satellite: np.ndarray, terminal: np.ndarray,
                     center: np.ndarray) -> np.ndarray:
    """Elevation and scan margins in radians; all must be nonnegative."""
    # Scalar math avoids three small NumPy cross-product allocations at every
    # adaptive interval node. atan2 remains well-conditioned at boresight.
    sx, sy, sz = satellite
    ux, uy, uz = terminal
    cx, cy, cz = center
    ax, ay, az = ux - sx, uy - sy, uz - sz
    bx, by, bz = cx - sx, cy - sy, cz - sz

    def angle(x, y, z, xx, yy, zz):
        cross_x, cross_y, cross_z = y * zz - z * yy, z * xx - x * zz, x * yy - y * xx
        return math.atan2(math.sqrt(cross_x**2 + cross_y**2 + cross_z**2),
                          x * xx + y * yy + z * zz)

    elevation = math.pi / 2 - angle(-ax, -ay, -az, ux, uy, uz)
    scan = angle(bx, by, bz, -sx, -sy, -sz)
    return np.array([elevation - np.deg2rad(cfg.elevation_min_deg),
                     np.deg2rad(cfg.scan_max_deg) - scan])


# 利用角度变化率上界细分时间区间，确认连续覆盖。
def certified_windows(margins: Callable[[float], np.ndarray], start: float, end: float,
                      rates: np.ndarray, tolerance: float = COVERAGE_TIME_TOL_S
                      ) -> list[tuple[float, float]]:
    """Certify continuous windows with componentwise Lipschitz rate bounds.

    At the midpoint, margin +/- rate * half-width bounds every instant in
    the interval. Ambiguous intervals subdivide down to ``tolerance``;
    unresolved slivers are conservatively excluded. The result thus locates
    threshold roots to tolerance while excluding any midpoint false positive.
    """
    if tolerance <= 0 or np.any(np.asarray(rates) < 0):
        raise ValueError("tolerance must be positive and rate bounds nonnegative")
    if end <= start:
        return []
    accepted: list[tuple[float, float]] = []
    stack = [(float(start), float(end))]
    while stack:
        left, right = stack.pop()
        midpoint = (left + right) * 0.5
        value = np.asarray(margins(midpoint))
        bound = rates * ((right - left) * 0.5)
        if np.all(value >= bound):
            accepted.append((left, right))
        elif np.any(value < -bound - 2e-14):
            continue
        elif right - left > tolerance:
            stack.append((midpoint, right))
            stack.append((left, midpoint))
    accepted.sort()
    merged: list[tuple[float, float]] = []
    for left, right in accepted:
        if merged and left <= merged[-1][1] + 1e-12:
            merged[-1] = (merged[-1][0], right)
        else:
            merged.append((left, right))
    return merged


# 只有整个时隙都落在连续覆盖窗口内，才标记为可服务。
def full_slot_mask(windows: list[tuple[float, float]], slots: int, dt: float) -> np.ndarray:
    starts = np.arange(slots, dtype=np.float64) * dt
    ends = starts + dt
    result = np.zeros(slots, dtype=bool)
    for left, right in windows:
        result |= (starts >= left) & (ends <= right)
    return result


# 按 v12 抛物线方向图求线性接收增益；输入角度为弧度。
def antenna_gain_linear(cfg: Config, off_axis_rad: np.ndarray) -> np.ndarray:
    """v12 Eq. (8): rotationally symmetric parabolic approximation."""
    off_axis_deg = np.rad2deg(np.asarray(off_axis_rad))
    attenuation = np.minimum(12.0 * (off_axis_deg / cfg.beamwidth_3db_deg)**2,
                             cfg.max_attenuation_db)
    return 10.0 ** ((cfg.rx_gain_dbi - attenuation) / 10.0)


# 按业务强度生成泊松数据包到达，再换算为 bit。
def traffic_arrivals(cfg: Config, rng: np.random.Generator) -> np.ndarray:
    cell_weight = np.ones(cfg.cells)
    if cfg.traffic == "hotspot":
        cell_weight[:max(1, math.ceil(cfg.cells * 0.2))] = 3.0
        cell_weight /= cell_weight.mean()
    time_weight = np.ones(cfg.slots)
    if cfg.traffic == "bursty":
        time_weight.fill(0.5)
        time_weight[cfg.slots // 3:2 * cfg.slots // 3] = 2.0
    mean_packets = (cfg.arrival_rate_bps * cfg.load_multiplier * cfg.dt / cfg.packet_bits
                    * time_weight[:, None]
                    * np.repeat(cell_weight, cfg.users_per_cell)[None, :])
    return rng.poisson(mean_packets).astype(np.float64) * cfg.packet_bits


# 一次生成轨道、覆盖、增益和到达量，避免算法间输入不一致。
def build_scene(cfg: Config, seed: int) -> Scene:
    cfg.validate()
    # 布局与业务使用独立随机流，调整负载不会重新移动终端。
    layout_stream, traffic_stream = np.random.SeedSequence(seed).spawn(2)
    centers, terminals, cell_of = ground_layout(cfg, np.random.default_rng(layout_stream))
    # 距离和增益在中点采样；完整覆盖另做连续时间检查。
    times = (np.arange(cfg.slots) + 0.5) * cfg.dt
    satellite_mid = satellite_positions(cfg, times)
    terminal_vectors = terminals[None, None, :, :] - satellite_mid[:, :, None, :]
    distances = np.linalg.norm(terminal_vectors, axis=-1)
    center_vectors = centers[None, None, :, :] - satellite_mid[:, :, None, :]
    terminal_directions = terminal_vectors / distances[..., None]
    center_directions = _unit(center_vectors)
    cosine = np.einsum("tscd,tsud->tscu", center_directions, terminal_directions)
    # 离轴角是终端方向与接收波束中心方向的夹角。
    off_axis = np.arccos(np.clip(cosine, -1.0, 1.0))
    # 子载波使用同一中心频率的路径增益，采用频带内平坦信道近似。
    receive_gain = antenna_gain_linear(cfg, off_axis)
    wavelength = LIGHT_SPEED_M_S / cfg.frequency_hz
    free_space = (wavelength / (4 * np.pi * distances))**2
    gains = (receive_gain * free_space[:, :, None, :]
             * 10 ** ((cfg.tx_gain_dbi - cfg.extra_loss_db) / 10)).astype(np.float32)
    # A ray below the terminal's geometric horizon passes through the Earth.
    # This is independent of the stricter business elevation/scan mask: visible
    # non-service transmitters must retain their interference path gains.
    # 地球遮挡才把该路径清零；不能用更严格的业务覆盖门限清掉干扰。
    above_horizon = np.einsum("tsud,ud->tsu", -terminal_vectors, terminals) > 0
    gains *= above_horizon[:, :, None, :]

    radius = EARTH_RADIUS_M + cfg.altitude_m
    angular_speed = math.sqrt(EARTH_MU / radius**3) + EARTH_ROTATION_RAD_S
    line_speed_bound = radius * angular_speed / cfg.altitude_m
    margin_rates = np.array([line_speed_bound, line_speed_bound + angular_speed])
    cover = np.zeros((cfg.slots, cfg.satellites, cfg.users), dtype=bool)
    records = []

    # 缓存重复查询的轨道位置，减少连续覆盖检查的计算量。
    @lru_cache(maxsize=4096)
    def positions_at(time: float) -> np.ndarray:
        # The dyadic subdivision nodes are shared by hundreds of terminals.
        return satellite_positions(cfg, time)

    for satellite in range(cfg.satellites):
        for user in range(cfg.users):
            terminal, center = terminals[user], centers[cell_of[user]]

            def margins(time: float) -> np.ndarray:
                return coverage_margins(cfg, positions_at(time)[satellite],
                                        terminal, center)

            windows = certified_windows(margins, 0.0, cfg.slots * cfg.dt, margin_rates)
            cover[:, satellite, user] = full_slot_mask(windows, cfg.slots, cfg.dt)
            records.extend({"s": satellite, "u": user, "start_s": left, "end_s": right}
                           for left, right in windows)
    # 小区只需至少一个终端有完整覆盖；具体分配仍逐终端检查。
    available = cover.reshape(cfg.slots, cfg.satellites, cfg.cells,
                               cfg.users_per_cell).any(axis=-1)
    # 新式（15）：连续检查L个建立时隙，再加首个可传业务时隙。
    eligible = np.zeros_like(available)
    for slot in range(max(0, cfg.slots - cfg.ho_slots)):
        eligible[slot] = np.all(available[slot:slot + cfg.ho_slots + 1], axis=0)
    arrivals = traffic_arrivals(cfg, np.random.default_rng(traffic_stream))
    return Scene(cfg, int(seed), centers, terminals, cell_of, cover, available,
                 eligible, gains, distances, arrivals, records, satellite_mid)


@lru_cache(maxsize=3)
def _reference_scene(reference_key, seed):
    return build_scene(Config.from_dict(json.loads(reference_key)), seed)


def scene_for(config, reference_key, seed):
    """从同一布局截取小区，再按目标总量缩放每终端的到达时序。"""
    reference = _reference_scene(reference_key, seed)
    cells, users = config.cells, config.users
    pattern = reference.arrivals[:, :users]
    totals = pattern.sum(axis=0)
    # 极短窗口偶尔抽不到包。此时均匀分摊，仍按配置注入规定总量。
    proportions = np.divide(pattern, totals[None, :], out=np.full_like(pattern, 1 / config.slots),
                            where=totals[None, :] > 0)
    arrivals = proportions * (config.arrival_rate_bps * config.dt * config.slots)
    return replace(reference, cfg=config, centers_ecef=reference.centers_ecef[:cells],
                   terminals_ecef=reference.terminals_ecef[:users], cell_of=reference.cell_of[:users],
                   cover=reference.cover[:, :, :users], available=reference.available[:, :, :cells],
                   eligible=reference.eligible[:, :, :cells], gains=reference.gains[:, :, :cells, :users],
                   distances=reference.distances[:, :, :users], arrivals=arrivals,
                   windows=[window for window in reference.windows if window['u'] < users])
