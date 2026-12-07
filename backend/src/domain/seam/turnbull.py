"""Discrete Turnbull non-parametric maximum likelihood estimator.

观测为区间删失 (L, R] 与右删失 (L, +inf)。把所有验衣端点排序为

    q_0 < q_1 < ... < q_m

后，质量只允许落在最内层区间 I_j = (q_{j-1}, q_j] 上：失效具体发生在该区间
哪一场，任何观测都分辨不出，这正是区间删失 NPMLE 的不可识别部分。单件观测
与最内层区间的相容关系为指示矩阵

    a_ij = 1 当且仅当 I_j 完全包含于 (L_i, R_i]，
           即 L_i <= q_{j-1} 且 q_j <= R_i。

对数似然 ``sum_i log(sum_j a_ij alpha_j)``，自洽（EM）迭代

    alpha_j <- (1/n) * sum_i a_ij alpha_j / sum_k a_ik alpha_k

从均匀初值单调爬坡到 NPMLE。极大似然值只锁定每个最内层区间的总质量
``alpha_j``；把 ``alpha_j`` 放到区间内不同场次得到的离散寿命曲线似然完全
相同，:func:`enumerate_curves` 据此枚举最早、均分、最晚三类代表，覆盖
"让观测记录出现概率最大的所有寿命曲线" 的取值边界。
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LifetimeCurve:
    """一条在离散场次上的寿命曲线（质量落点均为正整数场次）。"""

    shows: tuple[int, ...]
    mass: tuple[float, ...]
    survival: tuple[float, ...]
    log_likelihood: float

    def cdf_at(self, show) -> float:
        return float(sum(m for s, m in zip(self.shows, self.mass) if s <= show))


@dataclass(frozen=True)
class MassBlock:
    """Turnbull 最内层区间上的一块不可再分的极大似然质量。"""

    left_show: int   # 开区间左端 q_{j-1}
    right_show: int  # 闭区间右端 q_j
    mass: float


def _innermost_intervals(intervals, grid):
    """构造 (q_{j-1}, q_j] 区间及观测-区间相容指示矩阵。"""
    ends = grid
    blocks = [(int(ends[j - 1]), int(ends[j])) for j in range(1, len(ends))]
    matrix = np.array(
        [
            [
                1.0 if interval.left <= left and right <= interval.right
                else 0.0
                for left, right in blocks
            ]
            for interval in intervals
        ],
        dtype=float,
    )
    supported = matrix.sum(axis=0) > 0
    kept = [block for block, ok in zip(blocks, supported) if ok]
    return matrix[:, supported], kept


def _self_consistency(matrix, probabilities, tolerance, max_iterations):
    n_obs = matrix.shape[0]
    previous = None
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        compatible_mass = matrix @ probabilities  # 每件观测当前的似然，形状 (n,)
        if np.any(compatible_mass <= 0.0):
            raise ValueError("An observation became incompatible with the fitted curve.")
        weights = matrix * (probabilities[None, :] / compatible_mass[:, None])
        updated = weights.sum(axis=0) / n_obs
        updated /= updated.sum()
        if previous is not None and np.max(np.abs(updated - previous)) < tolerance:
            probabilities = updated
            break
        previous, probabilities = probabilities, updated
    likelihood = float(np.log(matrix @ probabilities).sum())
    return probabilities, likelihood, iterations


def _curve_from_placement(blocks, probabilities, placement, log_likelihood):
    shows, mass = [], []
    for (left, right), weight in zip(blocks, probabilities):
        if weight <= 0.0:
            continue
        candidates = list(range(left + 1, right + 1))
        if placement == "first":
            shows.append(candidates[0])
            mass.append(weight)
        elif placement == "last":
            shows.append(candidates[-1])
            mass.append(weight)
        else:  # even：区间内各整数场次均分
            share = weight / len(candidates)
            shows.extend(candidates)
            mass.extend([share] * len(candidates))
    order = np.argsort(shows)
    shows = tuple(int(shows[i]) for i in order)
    mass = tuple(round(float(mass[i]), 12) for i in order)
    survival = tuple(round(float(v), 12) for v in (1.0 - np.cumsum(mass)))
    return LifetimeCurve(shows=shows, mass=mass, survival=survival, log_likelihood=log_likelihood)


def fit(intervals, grid, tolerance=1e-10, max_iterations=10_000):
    if not intervals:
        raise ValueError("No observations were supplied for the lifetime fit.")
    matrix, blocks = _innermost_intervals(intervals, grid)
    if matrix.shape[1] == 0:
        raise ValueError("No candidate failure interval is compatible with the observations.")

    initial = np.full(len(blocks), 1.0 / len(blocks))
    probabilities, log_likelihood, iterations = _self_consistency(
        matrix, initial, tolerance, max_iterations
    )
    # 剔除数值零质量块。阈值取 1e-9：n 件观测下最小正质量量级为 1/n，本项目
    # 单批至多数千件（最小真实支撑约 1e-4），1e-9 远低于它，又能滤掉浮点残留。
    probabilities = np.where(probabilities < 1e-9, 0.0, probabilities)
    probabilities /= probabilities.sum()

    mass_blocks = [
        MassBlock(left_show=left, right_show=right, mass=round(float(weight), 12))
        for (left, right), weight in zip(blocks, probabilities)
        if weight > 0.0
    ]
    representative = _curve_from_placement(blocks, probabilities, "last", log_likelihood)
    # 宽度大于一场的最内层区间，其内部落点不可识别；这是"所有寿命曲线"的来源。
    free_blocks = [block for block in mass_blocks if block.right_show > block.left_show + 1]
    return {
        "representative": representative,
        "mass_blocks": mass_blocks,
        "log_likelihood": round(log_likelihood, 12),
        "iterations": iterations,
        "free_intervals": [
            {"left_show": block.left_show, "right_show": block.right_show, "mass": block.mass}
            for block in free_blocks
        ],
        "non_unique": bool(free_blocks),
    }


def enumerate_curves(fit_result, split=("first", "even", "last")):
    """枚举同一极大似然值下的代表性寿命曲线。

    真实不可识别空间是每个自由最内层区间上的连续单纯形，无法逐点穷举；
    这里给出工程决策所需的三个边界代表：质量压到区间最早场次、区间内均分、
    压到最晚场次（``fit`` 的代表曲线即最晚放置）。
    """
    blocks = [(item.left_show, item.right_show) for item in fit_result["mass_blocks"]]
    weights = np.array([item.mass for item in fit_result["mass_blocks"]], dtype=float)
    return [
        _curve_from_placement(blocks, weights, mode, fit_result["log_likelihood"])
        for mode in split
    ]
