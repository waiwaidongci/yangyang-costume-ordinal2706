"""Tests for the seam-life interval-censored workflow and box-label ledger."""
import math

import numpy as np
import pytest

from src.domain.seam.analysis import analyze
from src.domain.seam.contract import Observation, Parameters, normalize
from src.domain.seam.intervals import build_intervals
from src.domain.seam.labeling import BoxLedger, LabelConflict
from src.domain.seam.median import median_range, pick_label_show
from src.domain.seam.turnbull import LifetimeCurve, enumerate_curves, fit


def row(id, left, right=None, departed=False, inspected_at=1000):
    return {
        "id": id,
        "last_intact_show": left,
        "next_check_show": right,
        "departed_intact": departed,
        "inspected_at": inspected_at,
    }


# --------------------------------------------------------------------------
# 契约与区间
# --------------------------------------------------------------------------
def test_normalize_rejects_bad_censoring():
    with pytest.raises(ValueError):
        normalize([row("a", 3, 5), row("a", 2, 4)])  # id 重复
    # 退团仍完好且无下次验衣是合法右删失。
    assert normalize([row("a", 3, departed=True)])
    with pytest.raises(ValueError):
        normalize([row("a", 3, 5, departed=True)])  # 右删失不能带下次验衣
    with pytest.raises(ValueError):
        normalize([row("a", 5, 5)])  # 右端必须晚于左端
    with pytest.raises(ValueError):
        normalize([row("a", 5)])  # 非右删失必须给下次验衣


def test_pydantic_observation_bounds():
    Observation.model_validate(row("ok", 1, 2))
    with pytest.raises(Exception):
        Observation.model_validate({**row("bad", 1, 2), "unknown": 1})


def test_interval_coverage_and_right_censor():
    intervals, grid = build_intervals(normalize([row("a", 2, 5), row("b", 4, departed=True)]))
    by_id = {item.id: item for item in intervals}
    assert by_id["a"].covers(3) and by_id["a"].covers(5)
    assert not by_id["a"].covers(2) and not by_id["a"].covers(6)
    assert by_id["b"].right_censored and math.isinf(by_id["b"].right)
    assert by_id["b"].covers(9999) and not by_id["b"].covers(4)


# --------------------------------------------------------------------------
# Turnbull NPMLE
# --------------------------------------------------------------------------
def test_exact_failures_recover_empirical_distribution():
    # 单点区间 (t-1, t] 等价于在 t 处精确失效，NPMLE 应退化为经验分布。
    rows = normalize([row(f"e{i}", t - 1, t) for i, t in enumerate([2, 2, 5, 5, 5, 9])])
    intervals, grid = build_intervals(rows)
    result = fit(intervals, grid)
    curve = result["representative"]
    mass = dict(zip(curve.shows, curve.mass))
    assert mass[2] == pytest.approx(2 / 6)
    assert mass[5] == pytest.approx(3 / 6)
    assert mass[9] == pytest.approx(1 / 6)
    assert curve.survival[-1] == pytest.approx(0.0, abs=1e-9)


def test_kaplan_meier_reduction_with_right_censoring():
    # 构造在离散网格上可手算的右删失例子。端点网格为 1,2,3,5,10000，
    # 最内层区间块：(1,2]、(2,3]、(3,5]、(5,10000]。
    #   e1 (1,2]、e2 (1,2]      精确落在块 (1,2]
    #   f  (2,3]                精确落在块 (2,3]
    #   c  (3,+inf) 右删失      相容块 (3,5] 与 (5,10000]
    rows = normalize([
        row("e1", 1, 2),
        row("e2", 1, 2),
        row("f", 2, 3),
        row("c", 3, departed=True),
    ])
    intervals, grid = build_intervals(rows)
    result = fit(intervals, grid)
    blocks = {block.right_show: block.mass for block in result["mass_blocks"]}
    # 前两个精确块各锁 1/2 与 1/4；右删失质量 1/4 停在开放末端块。
    assert blocks[2] == pytest.approx(0.5)
    assert blocks[3] == pytest.approx(0.25)
    assert blocks[10000] == pytest.approx(0.25)
    curve = result["representative"]  # 最晚放置：(3,5] 块内质量落到第 5 场
    survival = dict(zip(curve.shows, curve.survival))
    assert survival[2] == pytest.approx(0.5)
    assert survival[3] == pytest.approx(0.25)
    assert sum(curve.mass) == pytest.approx(1.0)


def test_self_consistency_matches_brute_force_mle():
    rng = np.random.default_rng(42)
    rows = []
    for i in range(40):
        life = int(np.ceil(rng.lognormal(2.4, 0.4)))
        gap = int(rng.integers(1, 4))
        if rng.random() < 0.2:
            rows.append(row(f"c{i}", max(1, life - gap), departed=True))
        else:
            rows.append(row(f"f{i}", max(1, life - gap), life))
    intervals, grid = build_intervals(normalize(rows))
    result = fit(intervals, grid)

    # 用单纯形数值优化独立求一次极大似然，比对似然值。必须使用与 Turnbull
    # 相同的"观测-最内层区间"相容矩阵，否则比较的是另一个参数空间。
    from scipy.optimize import minimize

    from src.domain.seam.turnbull import _innermost_intervals

    matrix, blocks = _innermost_intervals(intervals, grid)
    k = matrix.shape[1]

    def neg_ll(alpha):
        probs = np.exp(alpha)
        probs /= probs.sum()
        return -np.log(matrix @ probs).sum()

    opt = minimize(neg_ll, np.zeros(k), method="SLSQP",
                   options={"maxiter": 1000, "ftol": 1e-12})
    assert opt.success
    assert result["log_likelihood"] == pytest.approx(-opt.fun, abs=1e-6)
    # 各最内层区间质量也应与独立优化逐块一致（含极小的正支撑块）。
    optimal = np.exp(opt.x)
    optimal /= optimal.sum()
    fitted_by_block = {(b.left_show, b.right_show): b.mass for b in result["mass_blocks"]}
    noise_floor = 1e-8  # 优化器在零块上的浮点残留可达 1e-9；真实支撑最小约 0.039
    for block, weight in zip(blocks, optimal):
        if weight < noise_floor:
            assert block not in fitted_by_block  # 数值零质量块已剔除
        else:
            assert fitted_by_block[block] == pytest.approx(weight, abs=1e-7)
    # fit 不得出现优化器正质量块之外的额外支撑。
    assert set(fitted_by_block) == {b for b, w in zip(blocks, optimal) if w >= noise_floor}


def test_non_identifiable_grid_enumerates_all_max_likelihood_curves():
    # 最内层区间 (2, 6] 宽度大于一场，质量落在其中哪一场都不改变似然。
    rows = normalize([
        row("a", 2, 6),
        row("b", 2, 6),
        row("c", 2, 8),
    ])
    intervals, grid = build_intervals(rows)
    result = fit(intervals, grid)
    assert result["non_unique"]
    free = result["free_intervals"]
    assert free == [{"left_show": 2, "right_show": 6, "mass": pytest.approx(1.0)}]
    curves = enumerate_curves(result)
    assert len({curve.log_likelihood for curve in curves}) == 1  # 全部曲线同似然
    first, even, last = curves
    for curve in curves:
        assert sum(curve.mass) == pytest.approx(1.0)
    # 极端分配把整段质量压到区间最早/最晚场次。
    assert first.shows == (3,)
    assert last.shows == (6,)
    assert even.shows == (3, 4, 5, 6) and all(m == pytest.approx(0.25) for m in even.mass)


# --------------------------------------------------------------------------
# 中位场次与箱签
# --------------------------------------------------------------------------
def test_median_range_and_policy_choices():
    curve = LifetimeCurve(
        shows=(4, 8, 12, 16),
        mass=(0.25, 0.25, 0.25, 0.25),
        survival=(0.75, 0.5, 0.25, 0.0),
        log_likelihood=0.0,
    )
    span = median_range(curve)
    assert (span.lower_show, span.upper_show) == (8, 12) and span.bounded
    assert pick_label_show(curve, "early").change_show == 8
    assert pick_label_show(curve, "late").change_show == 12
    balanced = pick_label_show(curve, "balanced")
    assert span.lower_show <= balanced.change_show <= span.upper_show
    assert 0.0 < balanced.failure_probability_by_label <= 0.5 + 1e-9


def test_unidentifiable_median_raises():
    curve = LifetimeCurve(shows=(4, 8), mass=(0.3, 0.1), survival=(0.7, 0.6), log_likelihood=0.0)
    span = median_range(curve)
    assert not span.bounded
    with pytest.raises(ValueError):
        pick_label_show(curve, "balanced")


def test_analyze_end_to_end_on_fixture():
    from src.domain.seam.fixture import sample_rows

    rows = normalize(sample_rows())
    report = analyze(rows, Parameters())
    assert report["observations"] == 120
    assert report["right_censored"] > 0
    decision = report["label"]
    assert decision.median_lower_show <= decision.change_show <= decision.median_upper_show
    # 合成数据中心在 12 场上下，给出合理的中位窗口而非退化值。
    assert 4 <= decision.median_lower_show <= decision.median_upper_show <= 30


# --------------------------------------------------------------------------
# 箱签状态机
# --------------------------------------------------------------------------
def test_late_inspection_rewrites_unsealed_label():
    ledger = BoxLedger("box-7")
    ledger.write_label(100, change_show=14, deadline_show=18, reason="初签")
    outcome = ledger.add_inspection(120, latest_safe_show=11)
    assert outcome["action"] == "label_rewritten"
    current = ledger.read_label()
    assert current["change_show"] == 11 and current["deadline_show"] == 11
    old = ledger.read_label(1)
    assert old["is_current"] is False and old["superseded"] is True
    assert ledger.read_label(1)["change_show"] == 14  # 旧签可回读


def test_late_inspection_after_sealing_keeps_label_and_adds_side_check():
    ledger = BoxLedger("box-8")
    ledger.write_label(100, change_show=14, deadline_show=18, reason="初签")
    ledger.seal(130)
    outcome = ledger.add_inspection(150, latest_safe_show=10)
    assert outcome["action"] == "side_check_scheduled"
    assert ledger.read_label()["change_show"] == 14  # 已封箱照旧签
    assert ledger.snapshot()["side_check_shows"] == (10,)
    with pytest.raises(LabelConflict):
        ledger.write_label(160, 9, 10, "封箱后禁改")


def test_non_advancing_inspection_leaves_label_untouched():
    ledger = BoxLedger("box-9")
    ledger.write_label(100, change_show=12, deadline_show=16, reason="初签")
    outcome = ledger.add_inspection(110, latest_safe_show=13)
    assert outcome["action"] == "deadline_unchanged"
    assert ledger.read_label()["version"] == 1


def test_concurrent_confirmation_first_writer_wins():
    ledger = BoxLedger("box-10")
    ledger.write_label(100, change_show=12, deadline_show=16, reason="初签")
    ledger.seal(140)
    # 同一确认时刻，补录与封箱/其它写操作竞争，后到者失败。
    with pytest.raises(LabelConflict):
        ledger.add_inspection(140, latest_safe_show=9)
    other = BoxLedger("box-11")
    other.write_label(100, 12, 16, "初签")
    with pytest.raises(LabelConflict):
        other.add_inspection(100, latest_safe_show=9)


def test_event_stream_is_ordered_and_replayable():
    ledger = BoxLedger("box-12")
    ledger.write_label(100, 14, 18, "初签")
    ledger.add_inspection(120, 11)
    ledger.seal(140)
    ledger.add_inspection(160, 8)
    times = [event.confirmed_at for event in ledger.events]
    assert times == sorted(times) and len(set(times)) == len(times)
    kinds = [event.kind for event in ledger.events]
    assert kinds == ["label_written", "label_rewritten", "box_sealed", "side_check_scheduled"]
    # 封箱后到达的查线不改变当前签，旧两版签均可回读。
    assert [ledger.read_label(v)["change_show"] for v in (1, 2)] == [14, 11]
