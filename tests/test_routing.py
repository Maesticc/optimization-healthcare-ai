"""Patient-to-hospital routes. No network: the route server is mocked."""

import io
import json
import urllib.request

import pytest

from triage import routing

MONAS = routing.DEFAULT_PATIENT_LOCATION


@pytest.fixture(autouse=True)
def no_retry_pause(monkeypatch):
    monkeypatch.setattr(routing, "RETRY_PAUSE_S", 0)
RSCM = (-6.197, 106.846)

OSRM_OK = {
    "code": "Ok",
    "routes": [{
        "distance": 6100.0,
        "duration": 600.0,
        "geometry": {"coordinates": [[106.8272, -6.1754], [106.84, -6.19], [106.846, -6.197]]},
    }],
}


def test_straight_line_distance_monas_to_rscm():
    assert routing.straight_line_km(MONAS, RSCM) == pytest.approx(3.2, abs=0.1)


def test_osrm_response_becomes_a_route_in_lat_lon_order():
    route = routing.parse_osrm(OSRM_OK)
    assert route.on_roads
    assert route.points[0] == (-6.1754, 106.8272)
    assert (route.distance_km, route.minutes) == (6.1, 10.0)


@pytest.mark.parametrize("data", [{"code": "NoRoute", "routes": []}, {"code": "Ok", "routes": []}])
def test_no_route_is_an_error(data):
    with pytest.raises(ValueError):
        routing.parse_osrm(data)


def test_road_route_uses_the_server_when_it_answers(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(OSRM_OK).encode()),
    )
    assert routing.road_route(MONAS, RSCM).on_roads


def test_road_route_falls_back_to_a_straight_line(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)

    def unreachable(request, timeout):
        raise OSError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    route = routing.road_route(MONAS, RSCM)
    assert not route.on_roads
    assert route.points == [MONAS, RSCM]
    assert route.minutes == pytest.approx(route.distance_km / routing.CITY_SPEED_KMH * 60)


def test_offline_mode_never_calls_the_server(monkeypatch):
    monkeypatch.setenv("TRIAGE_ROUTING", "offline")

    def fail(request, timeout):
        raise AssertionError("the route server was called")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    assert not routing.road_route(MONAS, RSCM).on_roads


def test_travel_minutes_offline_are_straight_line_estimates():
    minutes, on_roads = routing.travel_minutes(MONAS, [RSCM, MONAS])
    assert not on_roads
    assert minutes[0] == pytest.approx(routing.straight_minutes(MONAS, RSCM))
    assert minutes[1] == 0


def test_travel_table_by_road_with_a_gap_filled_by_the_estimate(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)
    table = {"code": "Ok", "durations": [[0, 600.0, None]]}
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(table).encode()),
    )
    far = (-6.30, 106.80)
    minutes, on_roads = routing.travel_minutes(MONAS, [RSCM, far])
    assert on_roads
    assert minutes[0] == 10.0
    assert minutes[1] == pytest.approx(routing.straight_minutes(MONAS, far))


def test_travel_table_failure_falls_back_to_estimates(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)

    def unreachable(request, timeout):
        raise OSError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    minutes, on_roads = routing.travel_minutes(MONAS, [RSCM])
    assert not on_roads and minutes[0] > 0


def test_one_failed_request_is_retried(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)
    calls = []

    def flaky(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("busy")
        return io.BytesIO(json.dumps(OSRM_OK).encode())

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert routing.road_route(MONAS, RSCM).on_roads
    assert len(calls) == 2


def test_google_maps_link_goes_from_the_patient_to_the_hospital():
    url = routing.google_maps_url(MONAS, "RSUD Tarakan, Jakarta")
    assert url.startswith("https://www.google.com/maps/dir/?api=1&")
    assert "origin=-6.1754%2C106.8272" in url
    assert "destination=RSUD+Tarakan%2C+Jakarta" in url
    assert "travelmode=driving" in url


# --------------------------------------------------------------------------
# Address search
# --------------------------------------------------------------------------

NOMINATIM_OK = [
    {"display_name": "Monumen Nasional, Gambir, Jakarta Pusat", "lat": "-6.1753924", "lon": "106.8271528"},
    {"display_name": "MONAS, Bekasi", "lat": "-6.23493", "lon": "107.01236"},
]


def test_nominatim_places_become_rounded_points():
    places = routing.parse_places(NOMINATIM_OK)
    assert places[0] == routing.Place("Monumen Nasional, Gambir, Jakarta Pusat", (-6.17539, 106.82715))
    assert len(places) == 2


@pytest.mark.parametrize("typed, tidy", [
    ("Jl. Jend. Sudirman No. 1", "Jalan Jenderal Sudirman 1"),
    ("jln kebon sirih no 10", "Jalan kebon sirih 10"),
    ("Jl.Thamrin", "Jalan Thamrin"),
    ("Gg. Mawar", "Gang Mawar"),
    ("Jalan Nologo 5", "Jalan Nologo 5"),  # "No" inside a word stays
    ("  Monas  ", "Monas"),
])
def test_address_abbreviations_are_spelled_out(typed, tidy):
    assert routing.tidy_address(typed) == tidy


def test_address_search_stays_around_jakarta(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)
    sent = []

    def answer(request, timeout):
        sent.append(request.full_url)
        return io.BytesIO(json.dumps(NOMINATIM_OK).encode())

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    places = routing.search_address("Jl. Monas")
    assert places[0].point == (-6.17539, 106.82715)
    url = sent[0]
    assert url.startswith(routing.NOMINATIM_URL)
    assert "q=Jalan+Monas" in url
    assert "countrycodes=id" in url and "bounded=1" in url


def test_address_search_failure_is_none_and_no_match_is_empty(monkeypatch):
    monkeypatch.delenv("TRIAGE_ROUTING", raising=False)

    def unreachable(request, timeout):
        raise OSError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    assert routing.search_address("Monas") is None
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: io.BytesIO(b"[]"))
    assert routing.search_address("Monas") == []


def test_address_search_offline_or_empty_never_calls_the_server(monkeypatch):
    def fail(request, timeout):
        raise AssertionError("the search server was called")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    monkeypatch.setenv("TRIAGE_ROUTING", "offline")
    assert routing.search_address("Monas") is None
    monkeypatch.delenv("TRIAGE_ROUTING")
    assert routing.search_address("   ") == []
