"""Hospital data and allocation rules.

`data/hospitals.json` lists 14 real general hospitals in Jakarta with an
emergency department. Locations come from OpenStreetMap (© OpenStreetMap
contributors, ODbL; the `osm` field names the map object). Classes (kelas) come
from Pergub DKI Jakarta 114/2021 for the provincial RSUDs and from the
Ministry of Health for the national hospitals: kelas A is class 1 here, B is 2,
C and D are 3. Bed counts are simulated; no live bed data is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from triage.safety import HIGH, LOW, MEDIUM

# Hospital class 1 is the most capable (tertiary referral centre), 3 the least.
# The class each risk level should ideally be treated at:
PREFERRED_CLASS = {HIGH: 1, MEDIUM: 2, LOW: 3}

# Low-risk patients are never sent to a class 1 hospital, so tertiary beds stay
# free for serious cases (mirrors tiered referral: low-risk patients go to
# primary care when class 2/3 hospitals are full).
ALLOWED_CLASSES = {HIGH: {1, 2, 3}, MEDIUM: {1, 2, 3}, LOW: {2, 3}}


@dataclass
class Hospital:
    id: str
    name: str
    hospital_class: int
    capacity: int
    ugd_capacity: int = 0
    location: tuple[float, float] = (0.0, 0.0)
    kelas: str = ""  # Indonesian hospital class (A-D), for display
    osm: str = ""    # OpenStreetMap object the location comes from
    current: int = 0
    ugd_current: int = 0

    @property
    def class_label(self) -> str:
        return f"Class {self.hospital_class}" + (f", kelas {self.kelas}" if self.kelas else "")

    def _uses_ugd(self, risk: str) -> bool:
        """UGD (emergency) beds are reserved for HIGH_RISK at class 1."""
        return (
            self.hospital_class == 1
            and risk == HIGH
            and self.ugd_current < self.ugd_capacity
        )

    def can_handle(self, risk: str) -> bool:
        if self.hospital_class not in ALLOWED_CLASSES[risk]:
            return False
        return self._uses_ugd(risk) or self.current < self.capacity

    def admit(self, risk: str) -> None:
        if not self.can_handle(risk):
            raise ValueError(f"{self.name} cannot admit a {risk} patient")
        if self._uses_ugd(risk):
            self.ugd_current += 1
        else:
            self.current += 1


def load_hospitals(path: str | Path) -> list[Hospital]:
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    hospitals = []
    for record in records:
        record = dict(record)
        record["location"] = tuple(record.get("location", (0.0, 0.0)))
        hospitals.append(Hospital(**record))
    ids = [h.id for h in hospitals]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate hospital ids in {path}")
    return hospitals


def hospital_order(
    risk: str, hospitals: list[Hospital], minutes: dict[str, float] | None = None
) -> list[Hospital]:
    """Hospitals in the order they should be tried for this risk level.

    The class comes first; within a class the shortest travel time from the
    patient (`minutes`, by hospital id) wins when it is known.
    """
    preferred = PREFERRED_CLASS[risk]
    minutes = minutes or {}

    def travel(h: Hospital) -> float:
        return minutes.get(h.id, 0.0)

    if risk == LOW:
        # Prefer the least specialised facility first.
        return sorted(hospitals, key=lambda h: (-h.hospital_class, travel(h)))
    # HIGH: class 1 first. MEDIUM: class 2 first, then the closest class.
    # Ties go to the more capable hospital.
    return sorted(
        hospitals,
        key=lambda h: (abs(h.hospital_class - preferred), h.hospital_class, travel(h)),
    )


def find_hospital(
    risk: str, hospitals: list[Hospital], minutes: dict[str, float] | None = None
) -> Hospital | None:
    """Return the first hospital able to admit a patient at this risk level."""
    for hospital in hospital_order(risk, hospitals, minutes):
        if hospital.can_handle(risk):
            return hospital
    return None


def is_downgrade(risk: str, hospital: Hospital) -> bool:
    """True when the hospital is less capable than this risk level calls for."""
    return hospital.hospital_class > PREFERRED_CLASS[risk]
