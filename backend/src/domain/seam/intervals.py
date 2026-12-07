"""Turn inspection registries into (L, R] lifetime intervals.

开线寿命 T 是离散场次上的取值。验衣只能告诉我们 T 落在两次验衣之间：

* 区间删失：L < T <= R，记为开区间左端、闭区间右端 (L, R]；
* 右删失（退团仍完好）：T > L，右端用 :data:`numpy.inf` 表示。

网格点取所有区间端点（左、右端）的并集，质量只允许落在这些候选场次上。
"""
from dataclasses import dataclass

import numpy as np

from src.domain.seam.contract import HORIZON


@dataclass(frozen=True)
class ObservationInterval:
    id: str
    left: int
    right: float  # 整数场次，或 numpy.inf 表示右删失
    right_censored: bool

    def covers(self, show) -> bool:
        """候选失效场次 show 是否与 (L, R] 相容（自洽算法的指示矩阵）。"""
        return self.left < show <= self.right


def build_intervals(rows):
    intervals = []
    endpoints = set()
    for row in rows:
        left = int(row["last_intact_show"])
        if row["departed_intact"]:
            right = float(np.inf)
            censored = True
            endpoints.add(left)
            # 右删失的开放右端需要一个有限哨兵进入网格：最大登记场次之后的那场。
            endpoints.add(HORIZON)
        else:
            right = int(row["next_check_show"])
            censored = False
            endpoints.add(left)
            endpoints.add(right)
        intervals.append(
            ObservationInterval(id=row["id"], left=left, right=right, right_censored=censored)
        )
    grid = np.array(sorted(endpoints), dtype=float)
    if grid[0] <= 0:
        raise ValueError("Inspection shows must be positive integers.")
    return intervals, grid
