"""戏服再开线寿命分析与换装箱签（区间/右删失 NPMLE 工作流）。

子包入口：
- ``contract``  观测字段、取值范围与计算参数
- ``intervals`` 把验衣记录解析成 (L, R] 寿命区间
- ``turnbull``  离散自洽 NPMLE，返回全部等概率最大的寿命曲线
- ``median``    中位场次范围与箱签场次选择
- ``labeling``  补录/封箱并发的事件溯源箱签状态机
- ``fixture``   固定随机种子的合成验衣数据
"""

from src.domain.seam.contract import (
    SLUG,
    TITLE,
    Observation,
    Parameters,
    normalize,
)
from src.domain.seam.intervals import ObservationInterval, build_intervals
from src.domain.seam.median import LabelDecision, median_range, pick_label_show
from src.domain.seam.turnbull import LifetimeCurve, fit
from src.domain.seam.labeling import (
    BoxLedger,
    SeamEvent,
)

__all__ = [
    "SLUG",
    "TITLE",
    "Observation",
    "Parameters",
    "normalize",
    "ObservationInterval",
    "build_intervals",
    "LifetimeCurve",
    "fit",
    "LabelDecision",
    "median_range",
    "pick_label_show",
    "BoxLedger",
    "SeamEvent",
]
