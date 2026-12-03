# 低轨卫星上行仿真最终版

这个目录可以单独运行。默认使用 3 颗卫星、40 个小区、800 个终端和 20 个 1 秒时隙。基准业务量是 150 MiB，开始时已有 135 MiB，后续陆续到达 15 MiB。每个场景分别执行轮询、基础贪心、联合 GA 和 PPO + 协调搜索。PPO 使用 `models/` 中的三份已训练权重，部署决策包含连续功率精修。

## 第一次看代码

| 先看 | 文件 | 从哪里读 |
|---|---|---|
| 1 | [settings.toml](settings.toml) | 读 `workload` 和 `scene`，弄清多少数据、多少终端、多少时隙。 |
| 2 | [run.py](run.py) | 读 `main()` 和 `run_case()`，看同一个场景如何交给四种算法。 |
| 3 | [engine/simulation.py](engine/simulation.py) | 读 `simulate()`，看每一隙怎样决策、执行、更新队列。 |
| 4 | [engine/physics.py](engine/physics.py) | 读 `step_core()`，看一次分配怎样变成传输量、干扰和停传记录。 |

之后再看算法。基础贪心和轮询在 [engine/rules.py](engine/rules.py)，联合 GA 在 [engine/ga.py](engine/ga.py)。PPO 从 [engine/ppo.py](engine/ppo.py) 的 `PpoScheduler.choose()` 开始。它先调用 [engine/policy.py](engine/policy.py) 生成初案，再调整资源分配和功率。建场景的入口在 [experiment.py](experiment.py)，轨道、覆盖与到达时序的计算在 [engine/geometry.py](engine/geometry.py)。

## 运行

用 PyCharm 单独打开这个目录，选择现有 `patent_satellite_v4` 虚拟环境的 Python 解释器，然后运行 `run.py`。在本机也可以从这个目录执行：

```powershell
# 先试跑基准点。四种方法都跑完整 20 隙，使用一个场景和一份 PPO 权重。
& '..\patent_satellite_v4\.venv\Scripts\python.exe' .\run.py --quick

# 正式实验。按设置跑所有配置和场景，同时生成四张图。
& '..\patent_satellite_v4\.venv\Scripts\python.exe' .\run.py
```

迁移到其他机器可用 Python 3.12，按 `requirements.txt` 安装依赖后执行 `python run.py`。仿真入口会加载 PyTorch。只重画已有结果时可以直接运行 `python plot.py <结果目录>`，绘图入口仅用 NumPy 和 Matplotlib。

## 改参数和找结果

- 改基准总业务量和先到比例，编辑 `workload.total_mib`、`workload.initial_fraction`。例如 200 MiB、90% 初始到达对应初始 180 MiB、后续 20 MiB。
- 改实验横坐标，编辑 `sweeps`。每张扫描图会包含当前基准点。小区数扫描固定每终端业务量，系统总量随小区数增加。
- 调整单终端功率上限或停传惩罚，编辑 `scene.power_max_w`、`scene.lambda0_bps`。功率图横轴是功率上限，最终 PPO 在活跃链路的上限八分之一与上限之间继续搜索实数功率。
- 调整 GA 或 PPO 搜索计算量，编辑 `ga`、`ppo`。当前权重最多支持 3 星、60 小区、每小区 20 终端、每星 6 波束和每波束 16 个资源块。运行入口会检查尺寸。
- 每轮在 `results/` 下创建独立目录。`settings.toml` 和 `experiment.json` 保存实际参数，`episodes.csv` 保存各次结果，`statistics.csv` 保存汇总，`figures/` 保存四张单图和一张合图。开启 `save_traces` 时，`traces/` 保存逐隙数组和核验记录。计时会受并行和首次编译影响。
