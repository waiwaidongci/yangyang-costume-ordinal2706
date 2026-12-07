"""Median-lifetime show range and the box-label change-out show."""
from dataclasses import dataclass

from src.domain.seam.contract import HORIZON
from src.domain.seam.turnbull import LifetimeCurve


@dataclass(frozen=True)
class MedianRange:
    # 使 S(show) >= 0.5 的最晚场次，与使 S(show) < 0.5 的最早场次。
    lower_show: int
    upper_show: int
    bounded: bool  # 右删失过多、半数失效场次无法确定时为 False


@dataclass(frozen=True)
class LabelDecision:
    change_show: int
    median_lower_show: int
    median_upper_show: int
    bounded: bool
    policy: str
    rationale: str
    # 箱签上同时写明，到该场次仍未换则在台上开线的累积概率（CDF 估值）。
    failure_probability_by_label: float


def median_range(curve: LifetimeCurve):
    shows = list(curve.shows)
    survival = list(curve.survival)
    # 在首个候选场次之前戏服全部完好。
    head = [(0, 1.0), *zip(shows, survival)]
    lower_show = max(show for show, surviving in head if surviving >= 0.5)
    upper_candidates = [show for show, surviving in head if surviving < 0.5]
    if not upper_candidates:
        # 右删失质量让曲线始终在 0.5 之上：中位寿命晚于观测窗口，无法定位。
        return MedianRange(lower_show=lower_show, upper_show=HORIZON, bounded=False)
    upper_show = min(upper_candidates)
    return MedianRange(lower_show=lower_show, upper_show=upper_show, bounded=True)


def pick_label_show(curve: LifetimeCurve, policy: str):
    span = median_range(curve)
    if not span.bounded:
        raise ValueError(
            "More than half the costumes are still intact at the horizon; "
            "the median change-out show is not identifiable."
        )
    low, high = span.lower_show, span.upper_show
    if low == high:
        choice = low
    elif policy == "early":
        choice = low
    elif policy == "late":
        choice = high
    else:  # balanced：中位范围居中，偶数宽度时取偏早的一场，少冒台上开线风险。
        choice = low + (high - low - 1) // 2
    if choice <= 0:
        raise ValueError("The fitted median falls before the first show; inspect the inputs.")
    failure = curve.cdf_at(choice)
    rationale = {
        "early": "偏早换装：优先避免台上开线，接受多占备用衣。",
        "balanced": "中位范围居中折中：兼顾备用衣占用与台上开线风险。",
        "late": "偏晚换装：尽量少占备用衣，接受更高的台上开线概率。",
    }[policy]
    return LabelDecision(
        change_show=choice,
        median_lower_show=low,
        median_upper_show=high,
        bounded=True,
        policy=policy,
        rationale=rationale,
        failure_probability_by_label=round(float(failure), 6),
    )
