from pathlib import Path

import pytest

from triage.hospitals import (
    MAX_SPECIALIST_DETOUR_MIN,
    PASSIVE_SUICIDAL,
    SPECIALTIES,
    SPECIALTY_FOR_FLAG,
    Hospital,
    find_hospital,
    hospital_order,
    is_downgrade,
    load_hospitals,
    nearest_emergency,
    needed_specialty,
)
from triage.safety import (
    CAUTION_PATTERNS,
    HIGH,
    LOW,
    MEDIUM,
    RED_FLAG_PATTERNS,
    SICK_INFANT,
    find_caution_flags,
    find_red_flags,
)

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
        if h.specialty:
            assert h.hospital_class == 1 and not h.kelas, h.name  # never for LOW
        else:
            assert KELAS_TO_CLASS[h.kelas] == h.hospital_class, h.name
        assert h.osm.split("/")[0] in {"node", "way", "relation"} or h.source, h.name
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



# --------------------------------------------------------------------------
# Specialist hospitals
# --------------------------------------------------------------------------


@pytest.fixture
def with_heart(hospitals):
    heart = Hospital("heart", "Heart", 1, capacity=1, ugd_capacity=1, specialty="heart")
    return [*hospitals, heart]


def test_every_specialty_is_in_the_bundled_data():
    found = {h.specialty for h in load_hospitals(DATA_FILE)} - {""}
    assert found == set(SPECIALTIES)


def test_specialty_flags_are_real_safety_rule_flags():
    red_flags = set(RED_FLAG_PATTERNS) | {SICK_INFANT}
    assert set(SPECIALTY_FOR_FLAG) <= red_flags
    assert set(SPECIALTY_FOR_FLAG.values()) <= set(SPECIALTIES)
    assert PASSIVE_SUICIDAL in CAUTION_PATTERNS


@pytest.mark.parametrize("text, specialty", [
    ("chest pain since this morning", "heart"),
    ("dada saya sakit dan sesak napas", "heart"),  # a warning sign is fine
    ("sudden weakness on the left side of the face and arm", "brain"),
    ("worst headache of my life, came on suddenly", "brain"),
    ("bayi 1 bulan demam dan tidak mau menyusu", "mother-child"),
    ("she wants to kill herself and has a rope ready", "mental"),
    ("he took 30 sleeping pills to kill himself", None),  # overdose: general ED
    ("he is not breathing", None),
    ("chest pain and now he is unconscious", None),  # two needs: general ED
    ("batuk ringan sudah dua hari", None),
])
def test_the_specialty_follows_the_red_flags(text, specialty):
    assert needed_specialty(find_red_flags(text), find_caution_flags(text)) == specialty


def test_a_mental_health_hospital_needs_no_other_warning_sign():
    self_harm = ["self-harm / bunuh diri"]
    assert needed_specialty(self_harm, [PASSIVE_SUICIDAL]) == "mental"
    assert needed_specialty(self_harm, ["possible poisoning / dugaan keracunan"]) is None


def test_general_order_leaves_specialists_out(with_heart):
    assert "heart" not in names(hospital_order(HIGH, with_heart))


def test_the_specialist_is_chosen_when_it_is_not_much_farther(with_heart):
    near = {"c1": 5.0, "heart": 5.0 + MAX_SPECIALIST_DETOUR_MIN}
    far = {"c1": 5.0, "heart": 6.0 + MAX_SPECIALIST_DETOUR_MIN}
    assert find_hospital(HIGH, with_heart, near, specialty="heart").id == "heart"
    assert find_hospital(HIGH, with_heart, far, specialty="heart").id == "c1"
    assert find_hospital(HIGH, with_heart, near).id == "c1"  # no specialty needed


def test_a_full_specialist_falls_back_to_a_general_hospital(with_heart):
    heart = with_heart[-1]
    heart.admit(HIGH)
    heart.admit(HIGH)
    assert find_hospital(HIGH, with_heart, specialty="heart").id == "c1"


def test_the_specialist_is_used_when_general_hospitals_are_full(with_heart):
    for h in with_heart[:3]:
        h.current, h.ugd_current = h.capacity, h.ugd_capacity
    far = {"c1": 5.0, "heart": 60.0}
    assert find_hospital(HIGH, with_heart, far, specialty="heart").id == "heart"


def test_low_risk_never_goes_to_a_specialist(with_heart):
    assert find_hospital(LOW, with_heart, specialty="heart").id == "c3"
    assert find_hospital(MEDIUM, with_heart, specialty="heart").id == "heart"


def test_unknown_specialty_rejected(tmp_path):
    f = tmp_path / "h.json"
    f.write_text(
        '[{"id": "a", "name": "A", "hospital_class": 1, "capacity": 1, "specialty": "eyes"}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_hospitals(f)


def test_specialist_label():
    heart = Hospital("h", "H", 1, capacity=1, specialty="heart")
    assert heart.class_label == "specialist: heart and blood vessels"


# --------------------------------------------------------------------------
# Nearest emergency departments
# --------------------------------------------------------------------------


def test_nearest_emergency_is_by_time_whatever_the_class(with_heart):
    minutes = {"c1": 30.0, "c2": 10.0, "c3": 20.0, "heart": 1.0}
    assert names(nearest_emergency(with_heart, minutes)) == ["c2", "c3", "c1"]
    assert names(nearest_emergency(with_heart, minutes, count=1)) == ["c2"]
