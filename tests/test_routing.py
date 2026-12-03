"""Patient-to-hospital routes. No network: the route server is mocked."""

import io
import json
import urllib.request

import pytest

from triage import routing

MONAS = routing.DEFAULT_PATIENT_LOCATION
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
