"""Hospital data and allocation rules.

`data/hospitals.json` lists real hospitals in Jakarta with an emergency
department:

- General hospitals. Classes (kelas) come from Pergub DKI Jakarta 114/2021 for
  the provincial RSUDs and from the Ministry of Health for the national
  hospitals: kelas A is class 1 here, B is 2, C and D are 3.
- Specialist hospitals (heart, brain, mother and child, mental health), used
  only when the patient's red flags call for one. They are class 1 here only
  so that low-risk patients are never sent there.

Locations come from OpenStreetMap (© OpenStreetMap contributors, ODbL; the
`osm` field names the map object). RS Jantung Harapan Kita is not on
OpenStreetMap by name, so its location comes from Wikipedia (`source`). Bed
counts are simulated; no live bed data is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from triage.safety import HIGH, LOW, MEDIUM, SICK_INFANT, STROKE

# Hospital class 1 is the most capable (tertiary referral centre), 3 the least.
# The class each risk level should ideally be treated at:
PREFERRED_CLASS = {HIGH: 1, MEDIUM: 2, LOW: 3}

# Low-risk patients are never sent to a class 1 hospital, so tertiary beds stay
# free for serious cases (mirrors tiered referral: low-risk patients go to
# primary care when class 2/3 hospitals are full).
ALLOWED_CLASSES = {HIGH: {1, 2, 3}, MEDIUM: {1, 2, 3}, LOW: {2, 3}}

# What each type of specialist hospital treats, for display.
SPECIALTIES = {
    "heart": "heart and blood vessels",
    "brain": "brain and nerves",
    "mother-child": "mothers and babies",
    "mental": "mental health",
}

# Red flags that a specialist hospital treats best. Any other red flag
# (cardiac arrest, not breathing, heavy bleeding...) needs the nearest general
# emergency department, so it rules the specialist out.
SPECIALTY_FOR_FLAG = {
    "chest pain / nyeri dada": "heart",
    STROKE: "brain",
    "sudden severe headache / sakit kepala hebat mendadak": "brain",
    SICK_INFANT: "mother-child",
    "self-harm / bunuh diri": "mental",
}
# The only warning sign that still allows a mental health hospital.
PASSIVE_SUICIDAL = "passive suicidal thoughts / ingin mati"

# The specialist is chosen only if it is at most this many minutes farther
# than the general hospital; otherwise reaching care sooner matters more.
MAX_SPECIALIST_DETOUR_MIN = 15


@dataclass
class Hospital:
    id: str
    name: str
    hospital_class: int
    capacity: int
    ugd_capacity: int = 0
    location: tuple[float, float] = (0.0, 0.0)
    kelas: str = ""      # Indonesian hospital class (A-D), for display
    specialty: str = ""  # a key of SPECIALTIES; empty for a general hospital
    osm: str = ""        # OpenStreetMap object the location comes from
    source: str = ""     # where the location comes from, when not OpenStreetMap
    current: int = 0
    ugd_current: int = 0

    @property
    def class_label(self) -> str:
        if self.specialty:
            return f"specialist: {SPECIALTIES[self.specialty]}"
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
    for h in hospitals:
        if h.specialty and h.specialty not in SPECIALTIES:
            raise ValueError(f"Unknown specialty {h.specialty!r} for {h.name}")
    return hospitals


def hospital_order(
    risk: str, hospitals: list[Hospital], minutes: dict[str, float] | None = None
) -> list[Hospital]:
    """General hospitals in the order they should be tried for this risk level.

    The class comes first; within a class the shortest travel time from the
    patient (`minutes`, by hospital id) wins when it is known. Specialist
    hospitals are left out; see find_hospital.
    """
    preferred = PREFERRED_CLASS[risk]
    minutes = minutes or {}
    hospitals = [h for h in hospitals if not h.specialty]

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


def needed_specialty(red_flags: list[str], caution_flags: list[str] = ()) -> str | None:
    """The type of specialist hospital these symptoms call for, if any.

    Every red flag must point to the same specialty. A mental health hospital
    is chosen only when no other warning sign (such as possible poisoning) is
    mentioned, because those need a general emergency department first.
    """
    specialties = {SPECIALTY_FOR_FLAG.get(flag) for flag in red_flags}
    if len(specialties) != 1 or None in specialties:
        return None
    specialty = specialties.pop()
    if specialty == "mental" and set(caution_flags) - {PASSIVE_SUICIDAL}:
        return None
    return specialty


def nearest_specialist(
    specialty: str, risk: str, hospitals: list[Hospital],
    minutes: dict[str, float] | None = None,
) -> Hospital | None:
    """The closest specialist hospital of this type that can admit the patient.

    Low-risk patients are never sent to a specialist hospital.
    """
    if risk == LOW:
        return None
    minutes = minutes or {}
    options = [h for h in hospitals if h.specialty == specialty and h.can_handle(risk)]
    return min(options, key=lambda h: minutes.get(h.id, 0.0), default=None)


def find_hospital(
    risk: str, hospitals: list[Hospital], minutes: dict[str, float] | None = None,
    specialty: str | None = None,
) -> Hospital | None:
    """The hospital to send a patient at this risk level to.

    Normally the first general hospital able to admit them (hospital_order).
    When the symptoms call for a specialist hospital (`specialty`, from
    needed_specialty), the closest one is chosen instead, as long as it is at
    most MAX_SPECIALIST_DETOUR_MIN minutes farther than that general hospital.
    """
    general = next(
        (h for h in hospital_order(risk, hospitals, minutes) if h.can_handle(risk)), None
    )
    specialist = nearest_specialist(specialty, risk, hospitals, minutes) if specialty else None
    if specialist is None:
        return general
    if general is None or extra_minutes(specialist, general, minutes) <= MAX_SPECIALIST_DETOUR_MIN:
        return specialist
    return general


def extra_minutes(
    hospital: Hospital, other: Hospital, minutes: dict[str, float] | None
) -> float:
    """How many more minutes it takes to reach `hospital` than `other`."""
    minutes = minutes or {}
    return minutes.get(hospital.id, 0.0) - minutes.get(other.id, 0.0)


def nearest_emergency(
    hospitals: list[Hospital], minutes: dict[str, float], count: int = 3
) -> list[Hospital]:
    """The general hospitals closest to the patient, for first treatment,
    whatever their class or free beds."""
    general = [h for h in hospitals if not h.specialty]
    return sorted(general, key=lambda h: minutes.get(h.id, 0.0))[:count]


def is_downgrade(risk: str, hospital: Hospital) -> bool:
    """True when the hospital is less capable than this risk level calls for."""
    return hospital.hospital_class > PREFERRED_CLASS[risk]
