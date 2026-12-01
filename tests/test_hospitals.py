from pathlib import Path

import pytest

from triage.hospitals import (
    Hospital,
    find_hospital,
    hospital_order,
    is_downgrade,
    load_hospitals,
)
from triage.safety import HIGH, LOW, MEDIUM

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "hospitals.json"


@pytest.fixture
def hospitals():
    return [
        Hospital("c1", "Class 1", 1, capacity=1, ugd_capacity=1),
        Hospital("c2", "Class 2", 2, capacity=1),
        Hospital("c3", "Class 3", 3, capacity=1),
    ]


def names(hs):
    return [h.id for h in hs]


def test_bundled_hospital_data_loads():
    hs = load_hospitals(DATA_FILE)
    assert len(hs) >= 3
    assert {h.hospital_class for h in hs} == {1, 2, 3}
    for h in hs:
        assert isinstance(h.location, tuple) and len(h.location) == 2


def test_order_per_risk(hospitals):
    assert names(hospital_order(HIGH, hospitals)) == ["c1", "c2", "c3"]
    assert names(hospital_order(MEDIUM, hospitals)) == ["c2", "c1", "c3"]
    assert names(hospital_order(LOW, hospitals)) == ["c3", "c2", "c1"]


def test_high_risk_uses_ugd_then_normal_beds(hospitals):
    c1 = hospitals[0]
    c1.admit(HIGH)
    assert (c1.ugd_current, c1.current) == (1, 0)
    c1.admit(HIGH)
    assert (c1.ugd_current, c1.current) == (1, 1)
    assert not c1.can_handle(HIGH)


def test_ugd_is_reserved_for_high_risk(hospitals):
    c1 = hospitals[0]
    c1.admit(MEDIUM)  # takes the only normal bed
    assert not c1.can_handle(MEDIUM)
    assert c1.can_handle(HIGH)  # UGD bed still free


def test_low_risk_never_goes_to_class_1(hospitals):
    c1, c2, c3 = hospitals
    c2.admit(LOW)
    c3.admit(LOW)
    assert find_hospital(LOW, hospitals) is None
    assert not c1.can_handle(LOW)


def test_admit_refuses_when_full(hospitals):
    c3 = hospitals[2]
    c3.admit(LOW)
    with pytest.raises(ValueError):
        c3.admit(LOW)


def test_high_risk_falls_back_and_is_flagged_as_downgrade(hospitals):
    c1, c2, c3 = hospitals
    c1.admit(HIGH)
    c1.admit(HIGH)
    c2.admit(HIGH)
    chosen = find_hospital(HIGH, hospitals)
    assert chosen is c3
    assert is_downgrade(HIGH, chosen)


def test_upgrade_is_not_a_downgrade(hospitals):
    c1, c2, c3 = hospitals
    assert not is_downgrade(LOW, c2)
    assert not is_downgrade(MEDIUM, c1)
    assert is_downgrade(MEDIUM, c3)


def test_duplicate_ids_rejected(tmp_path):
    f = tmp_path / "h.json"
    f.write_text(
        '[{"id": "a", "name": "A", "hospital_class": 1, "capacity": 1},'
        ' {"id": "a", "name": "B", "hospital_class": 2, "capacity": 1}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_hospitals(f)
