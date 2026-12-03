"""Load experiment settings and build the single-factor sweeps."""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import tomllib

from engine.config import Config
from engine.geometry import scene_for
from engine.ppo import SearchOptions


ROOT = Path(__file__).resolve().parent
BITS_PER_MIB = 8 * 1024**2


@dataclass(frozen=True)
class Experiment:
    base: Config
    reference: Config
    cases: list[dict]
    configurations: dict[str, Config]
    ppo: SearchOptions
    model_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    convergence_seeds: tuple[int, ...]
    convergence_generations: int
    workers: int
    save_traces: bool

    def build_scene(self, config, seed):
        # JSON 只用作布局缓存的键，同一个种子与参考布局只生成一次。
        reference_key = json.dumps(self.reference.to_dict(), sort_keys=True)
        return scene_for(config, reference_key, seed)


def configure_payload(config, total_mib, initial_fraction, scale=1.0):
    # 两部分分别换算、缩放再相加，保留已归档实验的浮点运算顺序。
    # 连续搜索对极小的分数差也可能走不同分支，数学等价的写法不一定逐隙相同。
    early_mib = total_mib * initial_fraction
    late_bits = (total_mib - early_mib) * BITS_PER_MIB / config.users
    early_rate = early_mib * BITS_PER_MIB / (config.users * config.dt * config.slots)
    per_user = late_bits * scale + early_rate * scale * config.dt * config.slots
    return replace(config, initial_queue_bits=per_user * initial_fraction,
                   arrival_rate_bps=per_user * (1 - initial_fraction) / (config.dt * config.slots))


def load_experiment(path: Path, quick=False):
    with path.open('rb') as handle:
        settings = tomllib.load(handle)

    workload = settings['workload']
    total = workload['total_mib']
    initial = workload['initial_fraction']
    shape_rate = workload['arrival_shape_rate_bps']
    if not math.isfinite(total) or total <= 0 or not 0 <= initial <= 1:
        raise ValueError('total_mib must be positive and initial_fraction must be in [0, 1]')
    if not math.isfinite(shape_rate) or shape_rate <= 0:
        raise ValueError('arrival_shape_rate_bps must be positive')

    raw = Config.from_dict({**settings['scene'], **settings['ga']})
    base = configure_payload(raw, total, initial).validate()
    sweeps = settings['sweeps']
    reference = replace(raw, cells=sweeps['reference_cells'], arrival_rate_bps=shape_rate).validate()
    maximum_cells = base.cells if quick else max([base.cells, *sweeps['cells']])
    if maximum_cells > reference.cells:
        raise ValueError('reference_cells must cover the largest requested cell count')

    configurations = {}
    cases = []

    def add(axis, value, config):
        # 三张扫描图共用完全相同的基准点，只运行一次。
        params = json.dumps(config.validate().to_dict(), sort_keys=True, separators=(',', ':'))
        key = hashlib.sha256(params.encode()).hexdigest()[:16]
        configurations[key] = config
        cases.append(dict(axis=axis, value=value, config_id=key))

    for axis, base_value in (('payload_mib', total), ('power_max_w', base.power_max_w), ('cells', base.cells)):
        for value in ([base_value] if quick else sorted(set([*sweeps[axis], base_value]))):
            if axis == 'payload_mib':
                config = configure_payload(base, total, initial, scale=value / total)
            elif axis == 'power_max_w':
                config = replace(base, power_max_w=value)
            else:
                # 增加小区时，保持每终端的初始队列和到达率不变。
                config = replace(base, cells=value)
            add(axis, value, config)

    if not quick and sweeps['include_controls']:
        add('control', 'narrow_resources', replace(base, subcarriers=sweeps['narrow_subcarriers'],
                                                   subcarrier_bw_hz=sweeps['narrow_bandwidth_hz']))
        add('control', 'all_initial_batch', configure_payload(base, total, 1.0))

    ppo = settings['ppo']
    model_seeds = tuple(ppo['model_seeds'])
    experiment = settings['experiment']
    test_seeds = tuple(experiment['test_seeds'])
    convergence_seeds = tuple(experiment['convergence_seeds'])
    for seeds in (model_seeds, test_seeds, convergence_seeds):
        if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError('Seed lists must contain distinct nonnegative integers')

    options = SearchOptions(tuple(ppo['power_levels']), ppo['beam_rounds'], ppo['tone_passes'], ppo['power_sweeps'])
    levels = options.power_levels
    if not levels or any(not 0.125 <= level <= 1 for level in levels) or tuple(sorted(set(levels))) != levels:
        raise ValueError('PPO power_levels must be increasing and within [0.125, 1]')
    for value in (options.beam_rounds, options.tone_passes, options.power_sweeps):
        if type(value) is not int or value < 0:
            raise ValueError('PPO search budgets must be nonnegative integers')

    convergence_generations = experiment['convergence_generations']
    workers = experiment['workers']
    if any(type(value) is not int or value < 1 for value in (convergence_generations, workers)):
        raise ValueError('convergence_generations and workers must be positive integers')
    return Experiment(base, reference, cases, configurations, options, model_seeds[:1] if quick else model_seeds,
                      test_seeds[:1] if quick else test_seeds, convergence_seeds[:1] if quick else convergence_seeds,
                      convergence_generations, 1 if quick else workers, experiment['save_traces'])
