"""Deterministic synthetic inspection registry for the seam-life workflow."""
import numpy as np


def _one(i, rng):
    # 真实再开线寿命近似对数正态，中心落在第 10–14 场附近。
    true_life = int(np.ceil(rng.lognormal(mean=2.5, sigma=0.35)))
    true_life = max(1, min(true_life, 60))
    # 验衣按不固定节奏巡场，区间宽度 1–5 场。
    gap = int(rng.integers(1, 6))
    departed = rng.random() < 0.18
    inspected_at = 1_000 + i * 7 + int(rng.integers(0, 4))
    if departed:
        # 退团前最后一次验衣仍完好：右删失。
        last_intact = min(true_life - 1, int(rng.integers(1, 12)))
        last_intact = max(1, last_intact)
        return {
            "last_intact_show": last_intact,
            "next_check_show": None,
            "departed_intact": True,
            "inspected_at": inspected_at,
        }
    last_intact = max(0, true_life - gap)
    last_intact = max(1, last_intact)
    if last_intact >= true_life:
        last_intact = true_life - 1
    next_check = max(true_life, last_intact + 1)
    return {
        "last_intact_show": int(last_intact),
        "next_check_show": int(next_check),
        "departed_intact": False,
        "inspected_at": inspected_at,
    }


def sample_rows(n_rows=120):
    rng = np.random.default_rng(20261206)
    rows = []
    for i in range(n_rows):
        fields = _one(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value for key, value in fields.items()}
        rows.append({"id": f"costume-seam-{i + 1:03d}", **values})
    return rows
