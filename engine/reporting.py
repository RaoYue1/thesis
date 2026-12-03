# 结果导出：保存原始时序，按场景种子统计指标并生成报告和图表。
"""Lossless result exports and descriptive, paired experiment reporting."""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import t as student_t

METHOD_LABELS = {
    "joint_ga": "Joint GA", "greedy": "Greedy", "round_robin": "Round robin",
    "separate_ga": "Separate GA", "no_penalty_ga": "GA without penalty",
    "fixed_power_ga": "GA with full power",
}
# 停传按终端统计；总停传秒数与平均每终端停传时间分别保留。
METRICS = (
    "throughput_bits", "objective_bits", "total_penalty_bits", "mean_queue_bits",
    "total_stop_s", "mean_stop_s", "stop_ratio", "handover_count",
    "handover_completed_count", "handover_failed_count", "mean_solve_s",
    "p95_solve_s", "total_runtime_s", "geometry_s", "warmup_s", "audit_s", "export_s", "worker_wall_s",
)


# 统一用北京时间记录生成和完成时刻。
def local_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


# 将数组等对象转为 JSON 可保存的值；无效浮点数写为空值。
def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# 先写临时文件，再替换目标，避免留下半份 JSON。
def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


# 按行写 CSV；保留空闲记录，中文表格可直接用 Excel 打开。
def write_csv(path: Path, rows: Iterable[dict], fields: list[str] | None = None) -> None:
    iterator = iter(rows)
    first = next(iterator, None)
    if fields is None:
        fields = list(first or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        if first is not None:
            writer.writerow(json_safe(first))
        for row in iterator:
            writer.writerow(json_safe(row))
    os.replace(temporary, path)


# 按独立场景种子估计均值和95%区间；单种子不估计区间。
def mean_ci(values: Iterable[float]) -> dict[str, float | int]:
    """Two-sided Student t interval across independent replicate seeds."""
    data = np.asarray(list(values), dtype=float)
    data = data[np.isfinite(data)]
    n = len(data)
    if n == 0:
        return dict(n=0, mean=float("nan"), std=float("nan"),
                    ci_low=float("nan"), ci_high=float("nan"))
    mean = float(np.mean(data))
    if n < 2:
        return dict(n=n, mean=mean, std=float("nan"),
                    ci_low=float("nan"), ci_high=float("nan"))
    std = float(np.std(data, ddof=1))
    half = float(student_t.ppf(.975, n - 1) * std / math.sqrt(n))
    return dict(n=n, mean=mean, std=std, ci_low=mean-half, ci_high=mean+half)
