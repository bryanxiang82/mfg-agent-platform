"""In-memory stand-in for an EAM (enterprise asset management) system.

It behaves like a well-designed real one in the way that matters here:
creating a repair request with an idempotency key that was already used
returns the existing request instead of creating a second one.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import asdict, dataclass, field


@dataclass
class Equipment:
    code: str
    name: str
    line: str
    status: str


@dataclass
class RepairRequest:
    number: str
    equipment_code: str
    symptom: str
    priority: str
    requested_by: str
    status: str = "open"


@dataclass
class FakeEAM:
    equipment: dict[str, Equipment] = field(default_factory=lambda: {
        e.code: e for e in [
            Equipment("CNC-01", "五轴加工中心 1#", "机加线 A", "running"),
            Equipment("CNC-02", "五轴加工中心 2#", "机加线 A", "alarm: spindle overheating"),
            Equipment("IMM-07", "注塑机 7#", "注塑车间", "stopped: mold change"),
            Equipment("AGV-03", "AGV 小车 3#", "总装物流", "running"),
        ]
    })
    requests: dict[str, RepairRequest] = field(default_factory=dict)
    by_key: dict[str, str] = field(default_factory=dict)
    create_calls: int = 0
    shift_notes: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._numbers = itertools.count(1001)
        self._lock = threading.Lock()

    def get_equipment(self, code: str) -> dict:
        e = self.equipment.get(code.upper())
        if e is None:
            raise KeyError(f"no equipment with code {code!r}")
        return asdict(e)

    def find_equipment(self, keyword: str) -> list[dict]:
        k = keyword.lower()
        return [asdict(e) for e in self.equipment.values()
                if k in e.code.lower() or k in e.name.lower() or k in e.line.lower()]

    def open_requests(self, code: str) -> list[dict]:
        return [asdict(r) for r in self.requests.values()
                if r.equipment_code == code.upper() and r.status == "open"]

    def add_shift_note(self, equipment_code: str, note: str) -> dict:
        self.get_equipment(equipment_code)
        entry = {"equipment_code": equipment_code.upper(), "note": note}
        self.shift_notes.append(entry)
        return {"saved": True, **entry}

    def create_request(self, equipment_code: str, symptom: str, priority: str,
                       requested_by: str, idempotency_key: str) -> dict:
        with self._lock:
            self.create_calls += 1
            if idempotency_key in self.by_key:
                return {**asdict(self.requests[self.by_key[idempotency_key]]), "duplicate": True}
            self.get_equipment(equipment_code)
            number = f"RR-{next(self._numbers)}"
            self.requests[number] = RepairRequest(number, equipment_code.upper(), symptom, priority, requested_by)
            self.by_key[idempotency_key] = number
            return asdict(self.requests[number])
