"""Advance one real slot at a time and record the same metrics for all methods."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from .ga import optimize
from .models import SimulationResult, initial_state
from .physics import execute_slot, fitness
from .rules import _remaining, basic_plan, repair_plan, rr_plan


# 预分配逐隙记录，完整保留终端状态及资源动作。
def _trace_arrays(cfg, state):
    T, U, C, S, B, F = cfg.slots, cfg.users, cfg.cells, cfg.satellites, cfg.beams, cfg.subcarriers
    # T为时隙数、U为终端数、C为小区数；类别量-1表示空闲或无关联。
    traces = {
        "queue": np.zeros((T + 1, U)), "delivered": np.zeros((T, U)),
        "capacity": np.zeros((T, U)), "association": np.full((T, C), -1, np.int32),
        "switching": np.zeros((T, C), bool), "start": np.full((T, C), -1, np.int32),
        "completion": np.full((T, C), -1, np.int32), "target": np.full((T, C), -1, np.int32),
        "next_start_after": np.zeros((T, C), np.int32),
        "handover_completed": np.zeros((T, C), bool), "handover_failed": np.zeros((T, C), bool),
        "stop": np.zeros((T, U), bool), "served": np.zeros((T, U), bool),
        "beam_cells": np.full((T, S, B), -1, np.int32),
        "users": np.full((T, S, B, F), -1, np.int32), "power": np.zeros((T, S, B, F)),
        "sinr": np.zeros((T, S, B, F)), "interference": np.zeros((T, S, B, F)),
        "penalty": np.zeros(T), "solve_seconds": np.zeros(T), "repairs": np.zeros(T, np.int64),
    }
    traces["queue"][0] = state.queue
    return traces


# 顺序与 physics.step_core() 的返回值一致。
SLOT_FIELDS = (
    'delivered', 'capacity', 'beam_cells', 'users', 'power', 'sinr', 'interference',
    'start', 'switching', 'handover_completed', 'handover_failed', 'stop', 'served', 'penalty', 'repairs',
)


def simulate(scene, method, ppo_scheduler=None):
    """四种方法共享同一个真实时隙循环，各自负责给出当隙调度。"""
    cfg = scene.cfg
    state = initial_state(scene)
    traces = _trace_arrays(cfg, state)
    remaining = _remaining(scene.available)
    convergence = []
    previous = None
    if method == 'ga':
        rng = np.random.default_rng(1_000_003 + scene.seed)
    elif method == 'ppo':
        if ppo_scheduler is None:
            raise ValueError('PPO requires a scheduler with loaded weights')
        choose = ppo_scheduler.choose
    else:
        choose = {'basic_greedy': basic_plan, 'round_robin': rr_plan}[method]

    started = perf_counter()
    for slot in range(cfg.slots):
        tick = perf_counter()
        if method == 'ga':
            # GA 排好剩余各隙，真实执行只用首隙。尾部只是下次搜索的初始候选。
            plan, history = optimize(scene, state, slot, rng, previous, remaining)
            plan = repair_plan(scene, state, slot, plan)
            convergence.extend(history)
            previous = plan.tail()
        else:
            plan = choose(scene, state, slot, remaining)
        traces['solve_seconds'][slot] = perf_counter() - tick

        # 这里才更新真实队列，并在隙末加入到达的业务。
        executed = execute_slot(scene, state, slot, plan)
        for name, value in zip(SLOT_FIELDS, executed, strict=True):
            traces[name][slot] = value
        traces['queue'][slot + 1] = state.queue
        traces['association'][slot] = state.association
        traces['completion'][slot] = state.finish
        traces['target'][slot] = state.target
        traces['next_start_after'][slot] = state.next_start_after

    delivered = float(traces['delivered'].sum())
    penalty = float(traces['penalty'].sum())
    stopped = traces['stop']
    busy = traces['queue'][:-1] > 0
    durations = np.zeros(cfg.users, dtype=int)
    longest = durations.copy()
    for row in stopped:
        durations = np.where(row, durations + 1, 0)
        longest = np.maximum(longest, durations)
    longest_seconds = longest[busy.any(axis=0)] * cfg.dt

    # 净收益以等效 bit 计量。停传比例的分母是确实有数据的终端-时隙数。
    summary = dict(objective_bits=delivered - penalty, throughput_bits=delivered, total_penalty_bits=penalty,
                   mean_stop_s=float(stopped.sum() * cfg.dt / cfg.users),
                   stop_ratio=float(stopped.sum() / busy.sum()) if busy.any() else None,
                   p95_longest_s=float(np.quantile(longest_seconds, .95)) if longest_seconds.size else 0.,
                   end_queue_bits=float(state.queue.sum()), repairs=int(traces['repairs'].sum()),
                   mean_solve_s=float(traces['solve_seconds'].mean()), total_runtime_s=perf_counter() - started)
    return SimulationResult(method, int(scene.seed), summary, traces, convergence)


def ga_convergence(scene, search_seed, generations):
    # 重复搜索的是同一个首隙问题。未来新增到达在候选预演中按零处理。
    fixed = replace(scene, cfg=replace(scene.cfg, generations=generations, stall_generations=generations + 1))
    state = initial_state(fixed)
    plan, history = optimize(fixed, state, 0, np.random.default_rng(search_seed))
    checked_score, _ = fitness(fixed, state, 0, plan)
    if abs(checked_score - history[-1]['best_fitness_bits']) > 1e-5:
        raise ValueError('GA convergence record disagrees with the physical objective')
    return history


