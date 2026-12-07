"""Event-sourced box-label ledger for late inspections and sealing races.

每条外部命令只产生一个确认事件，按 ``confirmed_at`` 单调折叠：

* ``label_written``  写出一张换装箱签（携带当时拟合出的最晚可靠场次）；
* ``inspection_added`` 补录一条晚到验衣记录，可能把最晚可靠场次提前；
* ``box_sealed``     封箱确认。

规则（对应题面）：

* 补录与封箱并发时，谁先确认听谁的——同一确认时刻后到者冲突拒绝；
* 封箱前晚到记录把最晚场次提前到原签场次之前：作废旧签、按新期限重算改签，
  改签结果作为该补录事件的结果落账；
* 已封箱：旧签不动，按旧签装衣，并在新期限之前插入一次台侧查线；
* 每次写签都保留只读版本，旧签随时可回读。
"""
from dataclasses import dataclass, field
from itertools import count
from typing import Any


@dataclass(frozen=True)
class SeamEvent:
    sequence: int
    confirmed_at: int
    kind: str  # label_written | label_rewritten | inspection_added | side_check_scheduled | box_sealed
    payload: dict[str, Any] = field(default_factory=dict)


class LabelConflict(RuntimeError):
    """同一时刻并发确认或非法状态迁移。"""


@dataclass
class _Label:
    version: int
    change_show: int
    deadline_show: int
    reason: str
    superseded: bool = False


class BoxLedger:
    def __init__(self, box_id: str):
        self.box_id = box_id
        self._events: list[SeamEvent] = []
        self._seq = count(1)
        self._labels: dict[int, _Label] = {}
        self._current_version: int | None = None
        self._sealed_at: int | None = None
        self._side_checks: list[int] = []
        self._last_confirmed_at: int | None = None

    # ---- 事件流基础 -----------------------------------------------------
    def _append(self, confirmed_at: int, kind: str, payload: dict[str, Any]) -> SeamEvent:
        if self._last_confirmed_at is not None and confirmed_at <= self._last_confirmed_at:
            if confirmed_at == self._last_confirmed_at:
                # 并发看谁先确认：同一时刻只接受一个确认，另一个显式冲突。
                raise LabelConflict(
                    f"Concurrent confirmation at {confirmed_at}; the earlier writer wins."
                )
            raise LabelConflict(
                f"Event at {confirmed_at} arrives after confirmation time {self._last_confirmed_at}."
            )
        event = SeamEvent(next(self._seq), confirmed_at, kind, payload)
        self._events.append(event)
        self._last_confirmed_at = confirmed_at
        return event

    # ---- 命令 -----------------------------------------------------------
    def write_label(self, confirmed_at: int, change_show: int, deadline_show: int, reason: str):
        """写一张新箱签；封箱后只允许读，不允许再写。"""
        if self._sealed_at is not None:
            raise LabelConflict("Box is sealed; the label is frozen and cannot be rewritten.")
        if change_show <= 0 or deadline_show < change_show:
            raise LabelConflict("Label requires positive change show not later than its deadline.")
        event = self._append(
            confirmed_at,
            "label_written",
            {"change_show": change_show, "deadline_show": deadline_show, "reason": reason},
        )
        if self._current_version is not None:
            self._labels[self._current_version].superseded = True
        self._store_label(event, reason)
        return self.snapshot()

    def add_inspection(self, confirmed_at: int, latest_safe_show: int, note: str = ""):
        """登记一条晚到验衣记录给出的新最晚可靠场次，并按封箱状态决定改签或查线。"""
        if latest_safe_show <= 0:
            raise LabelConflict("latest_safe_show must be a positive show number.")
        if self._current_version is None:
            self._append(
                confirmed_at,
                "inspection_added",
                {"latest_safe_show": latest_safe_show, "note": note, "effect": "recorded"},
            )
            return {"action": "recorded", **self.snapshot()}

        current = self._labels[self._current_version]
        if latest_safe_show >= current.change_show:
            # 最晚场次没有提前到原签之前，箱签不受影响。
            self._append(
                confirmed_at,
                "inspection_added",
                {"latest_safe_show": latest_safe_show, "note": note, "effect": "deadline_unchanged"},
            )
            return {"action": "deadline_unchanged", **self.snapshot()}

        if self._sealed_at is not None:
            # 已封箱照旧签装衣，在新期限前加一次台侧查线。
            self._side_checks.append(latest_safe_show)
            self._append(
                confirmed_at,
                "side_check_scheduled",
                {
                    "latest_safe_show": latest_safe_show,
                    "note": note,
                    "side_check_show": latest_safe_show,
                    "original_label_version": current.version,
                },
            )
            action = "side_check_scheduled"
        else:
            # 未封箱：旧签作废，按新期限改签（新签场次不晚于新最晚场次）。
            current.superseded = True
            new_change = min(current.change_show, latest_safe_show)
            reason = f"晚到验衣把最晚场次提前到 {latest_safe_show}，原签之前改签。"
            event = self._append(
                confirmed_at,
                "label_rewritten",
                {
                    "supersedes": current.version,
                    "latest_safe_show": latest_safe_show,
                    "note": note,
                    "change_show": new_change,
                    "deadline_show": latest_safe_show,
                    "reason": reason,
                },
            )
            self._store_label(event, reason)
            action = "label_rewritten"
        return {"action": action, **self.snapshot()}

    def seal(self, confirmed_at: int):
        if self._current_version is None:
            raise LabelConflict("Cannot seal a box that has no label.")
        if self._sealed_at is not None:
            raise LabelConflict("Box is already sealed.")
        self._append(confirmed_at, "box_sealed", {"label_version": self._current_version})
        self._sealed_at = confirmed_at
        return self.snapshot()

    def _store_label(self, event: SeamEvent, reason: str):
        label = _Label(
            version=event.sequence,
            change_show=event.payload["change_show"],
            deadline_show=event.payload["deadline_show"],
            reason=reason,
        )
        self._labels[label.version] = label
        self._current_version = label.version

    # ---- 读模型 ---------------------------------------------------------
    def read_label(self, version: int | None = None) -> dict[str, Any]:
        """回读当前签或指定版本的旧签。"""
        version = self._current_version if version is None else version
        if version not in self._labels:
            raise LabelConflict(f"Label version {version} does not exist.")
        label = self._labels[version]
        return {
            "box_id": self.box_id,
            "version": label.version,
            "change_show": label.change_show,
            "deadline_show": label.deadline_show,
            "reason": label.reason,
            "superseded": label.superseded,
            "is_current": version == self._current_version,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "box_id": self.box_id,
            "sealed": self._sealed_at is not None,
            "sealed_at": self._sealed_at,
            "current_label": self.read_label() if self._current_version is not None else None,
            "side_check_shows": tuple(self._side_checks),
            "label_versions": tuple(sorted(self._labels)),
            "event_count": len(self._events),
        }

    @property
    def events(self) -> tuple[SeamEvent, ...]:
        return tuple(self._events)
