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


# --------------------------------------------------------------------------
# Real Jakarta hospitals and travel time
# --------------------------------------------------------------------------

KELAS_TO_CLASS = {"A": 1, "B": 2, "C": 3, "D": 3}


def test_bundled_hospitals_are_real_jakarta_hospitals():
    hs = load_hospitals(DATA_FILE)
    assert len(hs) >= 10
    for h in hs:
        assert KELAS_TO_CLASS[h.kelas] == h.hospital_class, h.name
        assert h.osm.split("/")[0] in {"node", "way", "relation"}, h.name
        lat, lon = h.location
        assert -6.40 < lat < -6.05 and 106.65 < lon < 107.00, h.name  # inside Jakarta
        if h.hospital_class == 1:
            assert h.ugd_capacity > 0, h.name


def test_nearest_hospital_wins_within_a_class():
    near = Hospital("near", "Near", 1, capacity=1, ugd_capacity=1)
    far = Hospital("far", "Far", 1, capacity=1, ugd_capacity=1)
    minutes = {"near": 5.0, "far": 20.0}
    assert names(hospital_order(HIGH, [far, near], minutes)) == ["near", "far"]


def test_class_still_comes_before_distance(hospitals):
    # A nearby class 3 hospital never beats a distant class 1 for HIGH risk.
    minutes = {"c1": 30.0, "c2": 20.0, "c3": 1.0}
    assert names(hospital_order(HIGH, hospitals, minutes)) == ["c1", "c2", "c3"]
    assert names(hospital_order(LOW, hospitals, minutes)) == ["c3", "c2", "c1"]


def test_class_label_shows_the_indonesian_kelas():
    assert Hospital("x", "X", 1, capacity=1, kelas="A").class_label == "Class 1, kelas A"
    assert Hospital("y", "Y", 2, capacity=1).class_label == "Class 2"
