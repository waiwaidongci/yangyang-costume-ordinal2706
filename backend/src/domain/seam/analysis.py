"""End-to-end seam-life analysis: intervals -> NPMLE -> median -> box label."""
from src.domain.seam.contract import Parameters
from src.domain.seam.intervals import build_intervals
from src.domain.seam.median import pick_label_show
from src.domain.seam.turnbull import enumerate_curves, fit


def analyze(rows, parameters: Parameters | None = None):
    params = parameters or Parameters()
    intervals, grid = build_intervals(rows)
    fit_result = fit(
        intervals,
        grid,
        tolerance=params.tolerance,
        max_iterations=params.max_iterations,
    )
    curves = enumerate_curves(fit_result)
    # 所有等概率寿命曲线共享同一似然；分别给出其中位范围与箱签，
    # 主决策取代表性（自洽迭代直接产出的）曲线。
    decisions = [pick_label_show(curve, params.label_policy) for curve in curves]
    primary = pick_label_show(fit_result["representative"], params.label_policy)
    seen, distinct_labels = set(), []
    for decision in decisions:
        key = (decision.change_show, decision.median_lower_show, decision.median_upper_show)
        if key not in seen:
            seen.add(key)
            distinct_labels.append(
                {
                    "change_show": decision.change_show,
                    "median_lower_show": decision.median_lower_show,
                    "median_upper_show": decision.median_upper_show,
                }
            )
    return {
        "observations": len(rows),
        "right_censored": sum(1 for interval in intervals if interval.right_censored),
        "fit": fit_result,
        "curves": curves,
        "label": primary,
        "label_across_curves": distinct_labels,
    }
