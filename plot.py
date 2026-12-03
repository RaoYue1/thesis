"""Render the four study figures from a completed experiment folder."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


METHODS = {
    'round_robin': ('轮询', '#777BA7', 'v', ':'),
    'basic_greedy': ('基础贪心', '#C56E63', 's', '--'),
    'ga': ('GA', '#C58D37', 'D', '-.'),
    'ppo': ('PPO + 协调搜索', '#39876D', 'o', '-'),
}
SWEEPS = (
    ('payload_mib', '02_payload_reward', '总业务量（MiB）'),
    ('power_max_w', '03_power_reward', '单终端发射功率上限（W）'),
    ('cells', '04_cells_reward', '小区数量'),
)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_inputs(run_folder):
    experiment = json.loads((run_folder / 'experiment.json').read_text(encoding='utf-8'))
    rows = read_rows(run_folder / 'statistics.csv')
    objective = {(r['config_id'], r['method']): float(r['mean']) / 1e6
                 for r in rows if r['metric'] == 'objective_bits'}
    curves = {}
    # 直接使用本次运行记录的横坐标和配置编号。
    for axis, *_ in SWEEPS:
        cases = sorted((c for c in experiment['cases'] if c['axis'] == axis), key=lambda c: c['value'])
        curves[axis] = ([case['value'] for case in cases],
                        {method: [objective[case['config_id'], method] for case in cases] for method in METHODS})
    by_generation = defaultdict(list)
    for row in read_rows(run_folder / 'convergence.csv'):
        by_generation[int(row['generation'])].append(row)
    generations = sorted(by_generation)
    convergence = {'generation': np.array(generations)}
    for metric in ('best_fitness_bits', 'mean_fitness_bits'):
        convergence[metric] = [np.mean([float(row[metric]) for row in by_generation[generation]]) / 1e6
                               for generation in generations]
    return curves, convergence


def _plot_setup(output):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        family = "DejaVu Sans"
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "svg.fonttype": "none", "savefig.dpi": 200,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def style_axis(ax, xlabel, ylabel, legend, legend_anchor=None):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', color='#DDDDDD', linewidth=.75)
    ax.set_axisbelow(True)
    ax.tick_params(direction='in', top=True, right=True)
    ax.legend(loc=legend, bbox_to_anchor=legend_anchor, frameon=True, fancybox=False,
              edgecolor='#303030', facecolor='white', framealpha=1., fontsize=9)


def draw_convergence(ax, data):
    x = data['generation']
    ax.plot(x, data['best_fitness_bits'], label='GA 历史最优', color='#316FA5', linewidth=1.5)
    ax.plot(x, data['mean_fitness_bits'], label='GA 种群平均', color='#C58D37', linewidth=1.5, linestyle='--')
    style_axis(ax, '进化代数', '预测净收益（Mbit 等价值）', 'lower right')
    ax.set_xticks(np.arange(0, x[-1] + 1, max(1, round(x[-1] / 6))))
    ax.margins(x=.015)


def draw_sweep(ax, curve, definition):
    axis, _, xlabel = definition
    x, series = curve
    tick_labels = [f'{v:g}' for v in x]
    if axis == 'power_max_w':
        # 横坐标是实验中的功率上限。算法在每个实验内部决定实际发射功率。
        for key, (label, color, marker, style) in METHODS.items():
            ax.plot(x, series[key], label=label, color=color, linewidth=1.5,
                    marker=marker, markersize=4.5, linestyle=style)
        ax.set_xticks(x, tick_labels)
        ax.margins(x=.045)
        style_axis(ax, xlabel, '净收益（Mbit 等价值）', 'center right', (.985, .29))
    else:
        centers = np.arange(len(x))
        width = .19
        for i, (key, (label, color, _, _)) in enumerate(METHODS.items()):
            shift = (i - (len(METHODS) - 1) / 2) * width
            ax.bar(centers + shift, series[key], width=width * .91, label=label, color=color,
                   edgecolor='#303030', linewidth=.55)
        ax.set_xticks(centers, tick_labels)
        ax.margins(y=.08)
        style_axis(ax, xlabel, '净收益（Mbit 等价值）', 'upper left')


def render(run_folder):
    curves, convergence = load_inputs(run_folder)
    out = run_folder / 'figures'
    out.mkdir(exist_ok=True)
    plt = _plot_setup(out)
    plt.rcParams.update({'savefig.dpi': 220, 'figure.facecolor': 'white', 'axes.edgecolor': '#303030',
                         'axes.spines.top': True, 'axes.spines.right': True})

    def save(fig, name):
        for suffix in ('png', 'svg'):
            fig.savefig(out / f'{name}.{suffix}', bbox_inches='tight', pad_inches=.12)
        plt.close(fig)

    figures = [('01_ga_convergence', lambda ax: draw_convergence(ax, convergence))]
    for sweep in SWEEPS:
        figures.append((sweep[1], lambda ax, definition=sweep: draw_sweep(ax, curves[definition[0]], definition)))
    for name, draw in figures:
        fig, ax = plt.subplots(figsize=(6.9, 4.4))
        draw(ax)
        fig.tight_layout(pad=.8)
        save(fig, name)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.1))
    for ax, (_, draw) in zip(axes.flat, figures):
        draw(ax)
    fig.tight_layout(pad=.9, h_pad=1.5, w_pad=1.5)
    save(fig, 'current_four_figures')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_folder', type=Path)
    args = parser.parse_args()
    render(args.run_folder.resolve())


if __name__ == '__main__':
    main()
