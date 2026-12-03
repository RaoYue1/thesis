"""运行低轨卫星上行仿真，比较轮询、基础贪心、GA 和 PPO。"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
import hashlib
import multiprocessing
import os
from pathlib import Path
import shutil

# 多进程已有并行，每个进程只使用一个数值计算线程。
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from engine.audit import audit_result
from engine.policy import PpoPolicy
from engine.ppo import PpoScheduler
from engine.reporting import atomic_json, mean_ci, write_csv
from engine.simulation import ga_convergence, simulate
from experiment import ROOT, load_experiment


METHODS = ('round_robin', 'basic_greedy', 'ga', 'ppo')
METRICS = ('objective_bits', 'throughput_bits', 'total_penalty_bits', 'mean_stop_s', 'p95_longest_s')


def model_path(seed):
    return ROOT / 'models' / f'ppo_{seed}.pt'


@lru_cache(maxsize=6)
def load_policy(seed):
    return PpoPolicy.load(model_path(seed))


def run_case(experiment, config_id, seed, out):
    """一次任务使用同一个物理场景，分别运行四种方法。"""
    scene = experiment.build_scene(experiment.configurations[config_id], seed)
    runs = [(method, None) for method in METHODS if method != 'ppo']
    runs.extend(('ppo', model_seed) for model_seed in experiment.model_seeds)
    rows = []
    for method, model_seed in runs:
        scheduler = None
        label = method
        if method == 'ppo':
            scheduler = PpoScheduler(load_policy(model_seed), experiment.ppo, scene.cfg.users)
            label = f'ppo_{model_seed}'
        result = simulate(scene, method, scheduler)
        audit = audit_result(scene, result)
        if not audit['passed'] or result.summary['repairs']:
            raise ValueError(f'Simulation audit failed for {config_id}/{seed}/{label}: {audit}')

        if experiment.save_traces:
            folder = out / 'traces' / f'{config_id}_{seed}' / label
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / 'slots.npz', **result.traces)
            atomic_json(folder / 'audit.json', audit)
        rows.append(dict(config_id=config_id, seed=seed, method=method, model_seed=model_seed, **result.summary))
    return rows


def run_convergence(experiment, search_seed):
    # 搜索种子会变，场景及首隙状态固定。各代比较的是同一个问题。
    scene = experiment.build_scene(experiment.base, experiment.test_seeds[0])
    history = ga_convergence(scene, search_seed, experiment.convergence_generations)
    return [dict(search_seed=search_seed, **row) for row in history]


def run_tasks(pool, function, arguments):
    if pool is None:
        for args in arguments:
            yield function(*args)
        return
    futures = [pool.submit(function, *args) for args in arguments]
    for future in as_completed(futures):
        yield future.result()


def write_results(out, episodes, convergence):
    episodes.sort(key=lambda row: (row['config_id'], row['seed'], row['method'], row['model_seed'] or 0))
    convergence.sort(key=lambda row: (row['search_seed'], row['generation']))
    write_csv(out / 'episodes.csv', episodes)
    write_csv(out / 'convergence.csv', convergence)

    # 先把同一场景的三个 PPO 模型取平均，再跨场景求区间。
    by_scene = defaultdict(list)
    for row in episodes:
        by_scene[row['config_id'], row['method'], row['seed']].append(row)
    by_method = defaultdict(list)
    for (config_id, method, _), rows in by_scene.items():
        for metric in METRICS:
            by_method[config_id, method, metric].append(float(np.mean([row[metric] for row in rows])))
    statistics = [dict(config_id=key, method=method, metric=metric, **mean_ci(values))
                  for (key, method, metric), values in sorted(by_method.items())]
    write_csv(out / 'statistics.csv', statistics)


def evaluate_experiment(experiment, out, pool):
    jobs = [(experiment, key, seed, out) for key in experiment.configurations for seed in experiment.test_seeds]
    episodes = []
    for index, rows in enumerate(run_tasks(pool, run_case, jobs), start=1):
        episodes.extend(rows)
        print(f'场景 {index}/{len(jobs)} 完成，累计 {len(episodes)} 次算法运行', flush=True)

    searches = [(experiment, seed) for seed in experiment.convergence_seeds]
    convergence = [row for history in run_tasks(pool, run_convergence, searches) for row in history]
    write_results(out, episodes, convergence)
    return len(episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'settings.toml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quick', action='store_true', help='只跑基准配置、一个场景种子和第一份 PPO 权重')
    args = parser.parse_args()
    experiment = load_experiment(args.config, quick=args.quick)

    # 提前发现文件缺失或配置超出模型输入尺寸，避免耗时测试跑到一半才失败。
    model_hashes = {}
    for seed in experiment.model_seeds:
        caps = load_policy(seed).caps
        for cfg in experiment.configurations.values():
            limits = ((cfg.satellites, caps.satellites), (cfg.cells, caps.cells), (cfg.beams, caps.beams),
                      (cfg.subcarriers, caps.tones), (cfg.users_per_cell, caps.users_per_cell))
            if any(size > capacity for size, capacity in limits):
                raise ValueError(f'Configuration exceeds PPO model {seed} capacity: {caps}')
        model_hashes[seed] = hashlib.sha256(model_path(seed).read_bytes()).hexdigest()

    prefix = 'quick' if args.quick else 'full'
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = (args.output or ROOT / 'results' / f'{prefix}_{timestamp}').resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f'Output directory must be empty: {out}')
    shutil.copy2(args.config, out / 'settings.toml')
    atomic_json(out / 'experiment.json', {**asdict(experiment), 'quick': args.quick, 'model_sha256': model_hashes})

    if experiment.workers == 1:
        runs = evaluate_experiment(experiment, out, None)
    else:
        with ProcessPoolExecutor(max_workers=experiment.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            runs = evaluate_experiment(experiment, out, pool)

    from plot import render
    render(out)
    atomic_json(out / 'completion.json', dict(status='complete', runs=runs, quick=args.quick))
    print(f'仿真完成。结果目录 {out}')


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
