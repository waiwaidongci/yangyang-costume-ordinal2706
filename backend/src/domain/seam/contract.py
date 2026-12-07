"""Input contract for 戏服再开线寿命与换装箱签."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


SLUG = "yangyang-costume-seam-life"
TITLE = "戏服再开线寿命与换装箱签"
METHOD = "区间删失离散自洽 NPMLE（Turnbull）"

# 一场巡演最多登记到的场次，用作右删失的开放右端哨兵。
HORIZON = 10_000

# 箱签场次在中位范围内的取舍偏好：
# - early   偏早，宁可多占备用衣也不让台上开线；
# - balanced 折中，取中位范围居中的场次；
# - late    偏晚，尽量少占备用衣。
LabelPolicy = Literal["early", "balanced", "late"]


class Observation(BaseModel):
    """一件戏服两次验衣之间的开线登记。

    last_intact_show  最近一次确认线脚完好的验衣场次 L；
    next_check_show   下一次验衣场次 R，开线只知落在 (L, R]；退团仍完好时为空；
    departed_intact   退团时仍完好（右删失），此时 next_check_show 必须为空；
    inspected_at      验衣记录实际确认的时间戳（单调用于晚到补录排序）。
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    last_intact_show: int = Field(ge=1, le=HORIZON)
    next_check_show: int | None = Field(default=None, ge=1, le=HORIZON)
    departed_intact: bool = False
    inspected_at: int = Field(ge=0, le=10**12)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    label_policy: LabelPolicy = "balanced"
    # 自洽迭代停止阈值与最大轮数，收敛到 1e-10 量级保证箱签场次稳定。
    tolerance: float = Field(1e-10, gt=0.0, le=1e-4)
    max_iterations: int = Field(10_000, ge=50, le=100_000)


def normalize(rows):
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Observation IDs must be unique within a batch.")
    for row in rows:
        left = row["last_intact_show"]
        right = row["next_check_show"]
        if row["departed_intact"]:
            if right is not None:
                raise ValueError(
                    f"Departed-intact costume {row['id']} cannot carry a next inspection show."
                )
        elif right is None:
            raise ValueError(
                f"Costume {row['id']} needs a next inspection show unless it departed intact."
            )
        elif right <= left:
            raise ValueError(
                f"Costume {row['id']} has next check {right} not after last intact {left}."
            )
    return rows
